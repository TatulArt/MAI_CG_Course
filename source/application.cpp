#include "application.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <imgui.h>
#include <stb_image.h>
#include <vulkan/vulkan.h>

namespace application {
namespace {

struct Vec3 {
	float x = 0.0f;
	float y = 0.0f;
	float z = 0.0f;

	Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
	Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
	Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
};

float dot(const Vec3& a, const Vec3& b) {
	return a.x * b.x + a.y * b.y + a.z * b.z;
}

Vec3 cross(const Vec3& a, const Vec3& b) {
	return {
		a.y * b.z - a.z * b.y,
		a.z * b.x - a.x * b.z,
		a.x * b.y - a.y * b.x,
	};
}

Vec3 normalize(const Vec3& v) {
	const float len = std::sqrt(dot(v, v));
	if (len <= 1e-6f) {
		return {0.0f, 0.0f, 0.0f};
	}
	return {v.x / len, v.y / len, v.z / len};
}

// Column-major 4x4 matrix compatible with GLSL mat4.
struct Mat4 {
	float m[16] = {
		1.0f, 0.0f, 0.0f, 0.0f,
		0.0f, 1.0f, 0.0f, 0.0f,
		0.0f, 0.0f, 1.0f, 0.0f,
		0.0f, 0.0f, 0.0f, 1.0f,
	};

	static Mat4 identity() { return {}; }

	static Mat4 rotateX(float rad) {
		Mat4 r = identity();
		const float c = std::cos(rad);
		const float s = std::sin(rad);
		r.m[5] = c;
		r.m[6] = s;
		r.m[9] = -s;
		r.m[10] = c;
		return r;
	}

	static Mat4 rotateY(float rad) {
		Mat4 r = identity();
		const float c = std::cos(rad);
		const float s = std::sin(rad);
		r.m[0] = c;
		r.m[2] = -s;
		r.m[8] = s;
		r.m[10] = c;
		return r;
	}

	static Mat4 rotateZ(float rad) {
		Mat4 r = identity();
		const float c = std::cos(rad);
		const float s = std::sin(rad);
		r.m[0] = c;
		r.m[1] = s;
		r.m[4] = -s;
		r.m[5] = c;
		return r;
	}

	static Mat4 lookAt(const Vec3& eye, const Vec3& center, const Vec3& up) {
		const Vec3 f = normalize(center - eye);
		const Vec3 s = normalize(cross(f, up));
		const Vec3 u = cross(s, f);

		Mat4 r = identity();
		r.m[0] = s.x;
		r.m[4] = s.y;
		r.m[8] = s.z;

		r.m[1] = u.x;
		r.m[5] = u.y;
		r.m[9] = u.z;

		r.m[2] = -f.x;
		r.m[6] = -f.y;
		r.m[10] = -f.z;

		r.m[12] = -dot(s, eye);
		r.m[13] = -dot(u, eye);
		r.m[14] = dot(f, eye);
		return r;
	}

	// Vulkan clip space: Y points down, Z in [0, 1].
	static Mat4 perspective(float fov_y_rad, float aspect, float z_near, float z_far) {
		const float tan_half_fov = std::tan(fov_y_rad * 0.5f);
		Mat4 r{};
		r.m[0] = 1.0f / (aspect * tan_half_fov);
		r.m[5] = -1.0f / tan_half_fov;
		r.m[10] = z_far / (z_near - z_far);
		r.m[11] = -1.0f;
		r.m[14] = (z_far * z_near) / (z_near - z_far);
		r.m[15] = 0.0f;
		return r;
	}

	// Vulkan orthographic projection: Y points down, Z in [0, 1].
	static Mat4 ortho(float left, float right, float bottom, float top, float z_near, float z_far) {
		Mat4 r = identity();
		r.m[0] = 2.0f / (right - left);
		r.m[5] = -2.0f / (top - bottom);
		r.m[10] = 1.0f / (z_near - z_far);
		r.m[12] = -(right + left) / (right - left);
		r.m[13] = (top + bottom) / (top - bottom);
		r.m[14] = z_near / (z_near - z_far);
		return r;
	}

	Mat4 operator*(const Mat4& rhs) const {
		Mat4 out{};
		for (int col = 0; col < 4; ++col) {
			for (int row = 0; row < 4; ++row) {
				out.m[col * 4 + row] =
					m[0 * 4 + row] * rhs.m[col * 4 + 0] +
					m[1 * 4 + row] * rhs.m[col * 4 + 1] +
					m[2 * 4 + row] * rhs.m[col * 4 + 2] +
					m[3 * 4 + row] * rhs.m[col * 4 + 3];
			}
		}
		return out;
	}
};

struct Vertex {
	Vec3 pos;
	Vec3 normal;
	std::array<float, 2> uv;
};

using Vec4 = std::array<float, 4>;

struct alignas(16) LightingUniforms {
	Mat4 view_projection;
	Mat4 model;
	Mat4 light_view_projection;
	Vec4 camera_position;
	Vec4 camera_forward;
	Vec4 ambient;
	Vec4 light_direction;
	Vec4 light_color;
	Vec4 specular;
	Vec4 shadow_params;
};

static_assert(sizeof(Mat4) == 64);
static_assert(sizeof(LightingUniforms) == 304 && offsetof(LightingUniforms, camera_position) == 192);

struct MappedBuffer {
	VkBuffer buffer = VK_NULL_HANDLE;
	VmaAllocation allocation = VK_NULL_HANDLE;
	void* data = nullptr;
	VkDeviceSize size = 0;
};

struct DeviceBuffer {
	VkBuffer buffer = VK_NULL_HANDLE;
	VmaAllocation allocation = VK_NULL_HANDLE;
};

struct Texture {
	VkImage image = VK_NULL_HANDLE;
	VmaAllocation allocation = VK_NULL_HANDLE;
	VkImageView view = VK_NULL_HANDLE;
	VkSampler sampler = VK_NULL_HANDLE;
	VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
};

struct SamplingConstants {
	float time = 0.0f;
	float strength = 0.65f;
	float scale = 2.0f;
	uint32_t enabled = 0;
	uint32_t is_floor = 0;
};

static_assert(sizeof(SamplingConstants) == 20);

struct TextureSource {
	const char* name;
	const char* filename;
};

constexpr std::array<TextureSource, 3> texture_sources = {{
	{"Checkerboard", "checker.png"},
	{"Rabbit", "albedo.png"},
	{"Marble", "marble.png"},
}};

struct Pipeline {
	VkPipelineLayout layout = VK_NULL_HANDLE;
	VkPipeline handle = VK_NULL_HANDLE;
};

constexpr float deg_to_rad = 3.14159265358979323846f / 180.0f;

bool g_perspective = true;
std::array<float, 3> g_object_rotation = {};
bool g_rotation_playing = true;
float g_spin_speed_deg = 45.0f;
float g_spin_angle_deg = 0.0f;
double g_last_time = 0.0;
int g_selected_texture = 0;
bool g_sampling_enabled = false;
bool g_sampling_playing = true;
float g_sampling_speed = 1.0f;
SamplingConstants g_sampling;

std::array<float, 3> g_camera_position = {2.7f, 1.8f, 5.6f};
std::array<float, 3> g_camera_rotation = {-16.0f, 26.0f, 0.0f};
bool g_camera_dragging = false;
float g_fov_deg = 45.0f;
std::array<float, 3> g_specular_color = {1.0f, 1.0f, 1.0f};
float g_specular_strength = 0.5f;
float g_shininess = 32.0f;
std::array<float, 3> g_ambient_color = {1.0f, 1.0f, 1.0f};
float g_ambient_intensity = 0.24f;
std::array<float, 3> g_light_color = {1.0f, 1.0f, 1.0f};
std::array<float, 2> g_light_rotation = {-30.0f, 30.0f};
float g_light_intensity = 0.8f;
float g_shadow_extent = 5.0f;
float g_shadow_bias = 0.0015f;
constexpr uint32_t shadow_map_size = 2048;
constexpr VkFormat shadow_format = VK_FORMAT_D32_SFLOAT;
Texture g_shadow_map;
VkPipeline g_shadow_pipeline = VK_NULL_HANDLE;
bool g_shadow_initialized = false;

Pipeline g_scene_pipeline;
VkDescriptorSetLayout g_lighting_layout = VK_NULL_HANDLE;
VkDescriptorPool g_lighting_pool = VK_NULL_HANDLE;
MappedBuffer g_lighting_uniforms;
DeviceBuffer g_vertex_buffer;
DeviceBuffer g_index_buffer;
std::array<Texture, texture_sources.size()> g_textures{};
uint32_t g_index_count = 0;

template<size_t vertex_count>
void appendFace(
	const std::array<uint32_t, vertex_count>& corners,
	const std::array<Vec3, 12>& positions,
	const Vec3& outward_hint,
	std::vector<Vertex>& vertices,
	std::vector<uint32_t>& out_indices)
{
	const Vec3 origin = positions[corners[0]];
	const Vec3 first_edge = positions[corners[1]] - origin;
	const Vec3 normal = normalize(cross(first_edge, positions[corners[2]] - origin));
	const bool reversed = dot(normal, outward_hint) < 0.0f;
	const Vec3 outward = reversed ? normal * -1.0f : normal;

	// Project each face into a local plane. One scale for both axes preserves the pattern's aspect ratio.
	const Vec3 u_axis = normalize(first_edge);
	const Vec3 v_axis = cross(u_axis, outward);
	std::array<std::array<float, 2>, vertex_count> face_uv{};
	std::array<float, 2> min_uv{};
	std::array<float, 2> max_uv{};
	for (size_t i = 0; i < vertex_count; ++i) {
		const Vec3 offset = positions[corners[i]] - origin;
		face_uv[i] = {dot(offset, u_axis), dot(offset, v_axis)};
		for (size_t axis = 0; axis < 2; ++axis) {
			min_uv[axis] = std::min(min_uv[axis], face_uv[i][axis]);
			max_uv[axis] = std::max(max_uv[axis], face_uv[i][axis]);
		}
	}
	const float uv_scale = 1.0f / std::max(max_uv[0] - min_uv[0], max_uv[1] - min_uv[1]);

	// Each face gets separate vertices so the normal stays constant across it.
	const uint32_t first = static_cast<uint32_t>(vertices.size());
	for (size_t i = 0; i < vertex_count; ++i) {
		for (size_t axis = 0; axis < 2; ++axis) {
			const float center = 0.5f * (min_uv[axis] + max_uv[axis]);
			face_uv[i][axis] = std::clamp(0.5f + (face_uv[i][axis] - center) * uv_scale, 0.0f, 1.0f);
		}
		vertices.push_back({positions[corners[i]], outward, face_uv[i]});
	}
	for (uint32_t i = 1; i + 1 < vertex_count; ++i) {
		uint32_t second = first + i;
		uint32_t third = second + 1;
		if (reversed) {
			std::swap(second, third);
		}
		out_indices.insert(out_indices.end(), {first, second, third});
	}
}

void buildTruncatedTetrahedron(
	std::vector<Vertex>& out_vertices,
	std::vector<uint32_t>& out_face_indices)
{
	out_vertices.clear();
	out_face_indices.clear();

	const std::array<Vec3, 4> tet = {
		Vec3{ 1.0f,  1.0f,  1.0f},
		Vec3{ 1.0f, -1.0f, -1.0f},
		Vec3{-1.0f,  1.0f, -1.0f},
		Vec3{-1.0f, -1.0f,  1.0f},
	};

	// Each directed edge contributes the cut point nearest its starting corner.
	std::array<std::array<uint32_t, 4>, 4> cut_indices{};
	std::array<Vec3, 12> positions{};
	uint32_t cut_count = 0;
	for (size_t from = 0; from < tet.size(); ++from) {
		for (size_t to = 0; to < tet.size(); ++to) {
			if (from == to) {
				continue;
			}
			const Vec3 pos = tet[from] * (2.0f / 3.0f) + tet[to] * (1.0f / 3.0f);
			cut_indices[from][to] = cut_count;
			positions[cut_count++] = pos;
		}
	}

	// Each cut forms a triangular face.
	for (size_t corner = 0; corner < tet.size(); ++corner) {
		std::array<uint32_t, 3> tri{};
		size_t vertex = 0;
		for (size_t other = 0; other < tet.size(); ++other) {
			if (corner != other) {
				tri[vertex++] = cut_indices[corner][other];
			}
		}

		appendFace(tri, positions, tet[corner], out_vertices, out_face_indices);
	}

	const std::array<std::array<int, 3>, 4> face_cycles = {{
		{{1, 2, 3}},
		{{0, 3, 2}},
		{{0, 1, 3}},
		{{0, 2, 1}},
	}};

	for (const auto& face : face_cycles) {
		const int a = face[0];
		const int b = face[1];
		const int c = face[2];

		const std::array<uint32_t, 6> hex = {
			cut_indices[a][b],
			cut_indices[b][a],
			cut_indices[b][c],
			cut_indices[c][b],
			cut_indices[c][a],
			cut_indices[a][c],
		};

		const Vec3 outward_hint = tet[a] + tet[b] + tet[c];
		appendFace(hex, positions, outward_hint, out_vertices, out_face_indices);
	}
}

std::vector<uint32_t> readBinaryFile(const char* path) {
	std::ifstream file(path, std::ios::ate | std::ios::binary);
	const std::streamoff size = file.tellg();
	if (size <= 0 || size % sizeof(uint32_t) != 0) {
		std::cerr << "Missing or invalid shader binary: " << path << '\n';
		return {};
	}

	std::vector<uint32_t> buffer(static_cast<size_t>(size) / sizeof(uint32_t));
	file.seekg(0);
	if (!file.read(reinterpret_cast<char*>(buffer.data()), static_cast<std::streamsize>(size))) {
		std::cerr << "Failed to read shader binary: " << path << '\n';
		return {};
	}
	return buffer;
}

VkShaderModule createShaderModule(VkDevice device, const char* path) {
	const std::vector<uint32_t> code = readBinaryFile(path);
	if (code.empty()) {
		return VK_NULL_HANDLE;
	}

	const VkShaderModuleCreateInfo create_info = {
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = code.size() * sizeof(uint32_t),
		.pCode = code.data(),
	};

	VkShaderModule module = VK_NULL_HANDLE;
	if (vkCreateShaderModule(device, &create_info, nullptr, &module) != VK_SUCCESS) {
		std::cerr << "Failed to create shader module: " << path << '\n';
		return VK_NULL_HANDLE;
	}
	return module;
}

bool createMappedBuffer(VkBufferUsageFlags usage, VkDeviceSize size, MappedBuffer& buffer) {
	const VkBufferCreateInfo buffer_info = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};
	const VmaAllocationCreateInfo alloc_info = {
		.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
		         VMA_ALLOCATION_CREATE_MAPPED_BIT,
		.usage = VMA_MEMORY_USAGE_AUTO,
	};
	VmaAllocationInfo info{};
	auto allocator = graphics::internal::context.allocator;
	if (vmaCreateBuffer(allocator, &buffer_info, &alloc_info, &buffer.buffer, &buffer.allocation, &info) != VK_SUCCESS) {
		return false;
	}
	buffer.data = info.pMappedData;
	buffer.size = size;
	return true;
}

void destroyMappedBuffer(MappedBuffer& buffer) {
	if (buffer.buffer != VK_NULL_HANDLE) {
		vmaDestroyBuffer(graphics::internal::context.allocator, buffer.buffer, buffer.allocation);
		buffer = {};
	}
}

bool uploadBuffer(const MappedBuffer& buffer, const void* data) {
	std::memcpy(buffer.data, data, static_cast<size_t>(buffer.size));
	return vmaFlushAllocation(graphics::internal::context.allocator, buffer.allocation, 0, buffer.size) == VK_SUCCESS;
}

bool createDeviceBuffer(VkBufferUsageFlags usage, VkDeviceSize size, DeviceBuffer& buffer) {
	const VkBufferCreateInfo buffer_info = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};
	const VmaAllocationCreateInfo alloc_info = {
		.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
		.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
	};
	auto allocator = graphics::internal::context.allocator;
	return vmaCreateBuffer(allocator, &buffer_info, &alloc_info,
	                       &buffer.buffer, &buffer.allocation, nullptr) == VK_SUCCESS;
}

bool createTexture(uint32_t width, uint32_t height, Texture& texture) {
	auto& context = graphics::internal::context;
	constexpr VkFormat format = VK_FORMAT_R8G8B8A8_SRGB;
	const VkImageCreateInfo image_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = format,
		.extent = {width, height, 1},
		.mipLevels = 1,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
		.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
	};
	const VmaAllocationCreateInfo alloc_info = {
		.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
		.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
	};
	if (vmaCreateImage(context.allocator, &image_info, &alloc_info,
	                   &texture.image, &texture.allocation, nullptr) != VK_SUCCESS) {
		return false;
	}

	const VkImageViewCreateInfo view_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = texture.image,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = format,
		.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
	};
	if (vkCreateImageView(context.device, &view_info, nullptr, &texture.view) != VK_SUCCESS) {
		return false;
	}

	const VkSamplerCreateInfo sampler_info = {
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_LINEAR,
		.minFilter = VK_FILTER_LINEAR,
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
	};
	return vkCreateSampler(context.device, &sampler_info, nullptr, &texture.sampler) == VK_SUCCESS;
}

struct TexturePixels {
	std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> pixels{nullptr, &stbi_image_free};
	uint32_t width = 0;
	uint32_t height = 0;
	VkDeviceSize offset = 0;
};

bool copySceneData(VkCommandBuffer command_buffer, VkBuffer staging, VkDeviceSize vertex_size,
                   VkDeviceSize index_size, const std::array<TexturePixels, texture_sources.size()>& images) {
	const VkCommandBufferBeginInfo begin_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	if (vkBeginCommandBuffer(command_buffer, &begin_info) != VK_SUCCESS) {
		return false;
	}

	const VkBufferCopy vertex_copy = {0, 0, vertex_size};
	const VkBufferCopy index_copy = {vertex_size, 0, index_size};
	vkCmdCopyBuffer(command_buffer, staging, g_vertex_buffer.buffer, 1, &vertex_copy);
	vkCmdCopyBuffer(command_buffer, staging, g_index_buffer.buffer, 1, &index_copy);

	for (size_t i = 0; i < images.size(); ++i) {
		const TexturePixels& image = images[i];
		VkImageMemoryBarrier barrier = {
			.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
			.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
			.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
			.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.image = g_textures[i].image,
			.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
		};
		vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
		                     0, 0, nullptr, 0, nullptr, 1, &barrier);
		const VkBufferImageCopy copy = {
			.bufferOffset = image.offset,
			.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
			.imageExtent = {image.width, image.height, 1},
		};
		vkCmdCopyBufferToImage(command_buffer, staging, g_textures[i].image,
		                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);

		barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
		barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
		barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
		barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
		                     0, 0, nullptr, 0, nullptr, 1, &barrier);
	}
	const VkMemoryBarrier mesh_barrier = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT,
	};
	vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
	                     0, 1, &mesh_barrier, 0, nullptr, 0, nullptr);
	return vkEndCommandBuffer(command_buffer) == VK_SUCCESS;
}

bool uploadSceneData(const std::vector<Vertex>& vertices, const std::vector<uint32_t>& indices) {
	auto& context = graphics::internal::context;
	const VkDeviceSize vertex_size = vertices.size() * sizeof(Vertex);
	const VkDeviceSize index_size = indices.size() * sizeof(uint32_t);
	VkDeviceSize staging_size = vertex_size + index_size;
	std::array<TexturePixels, texture_sources.size()> images;
	for (size_t i = 0; i < images.size(); ++i) {
		const std::string path = std::string(TEXTURE_DIRECTORY) + "/" + texture_sources[i].filename;
		int width = 0;
		int height = 0;
		TexturePixels& image = images[i];
		image.pixels.reset(stbi_load(path.c_str(), &width, &height, nullptr, STBI_rgb_alpha));
		if (!image.pixels) {
			std::cerr << "Failed to decode " << path << ": " << stbi_failure_reason() << '\n';
			return false;
		}
		image.width = static_cast<uint32_t>(width);
		image.height = static_cast<uint32_t>(height);
		image.offset = staging_size;
		staging_size += VkDeviceSize(width) * height * STBI_rgb_alpha;
		if (!createTexture(image.width, image.height, g_textures[i])) {
			return false;
		}
	}

	if (!createDeviceBuffer(VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vertex_size, g_vertex_buffer) ||
	    !createDeviceBuffer(VK_BUFFER_USAGE_INDEX_BUFFER_BIT, index_size, g_index_buffer)) {
		return false;
	}
	MappedBuffer staging;
	if (!createMappedBuffer(VK_BUFFER_USAGE_TRANSFER_SRC_BIT, staging_size, staging)) {
		return false;
	}
	auto* staging_bytes = static_cast<std::byte*>(staging.data);
	std::memcpy(staging_bytes, vertices.data(), vertex_size);
	std::memcpy(staging_bytes + vertex_size, indices.data(), index_size);
	for (const TexturePixels& image : images) {
		std::memcpy(staging_bytes + image.offset, image.pixels.get(),
		            VkDeviceSize(image.width) * image.height * STBI_rgb_alpha);
	}

	VkCommandPool pool = VK_NULL_HANDLE;
	const VkCommandPoolCreateInfo pool_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
		.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
		.queueFamilyIndex = context.graphics_queue_index,
	};
	bool uploaded = false;
	if (vmaFlushAllocation(context.allocator, staging.allocation, 0, staging.size) == VK_SUCCESS &&
	    vkCreateCommandPool(context.device, &pool_info, nullptr, &pool) == VK_SUCCESS) {
		VkCommandBuffer command_buffer = VK_NULL_HANDLE;
		const VkCommandBufferAllocateInfo alloc_info = {
			.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
			.commandPool = pool,
			.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
			.commandBufferCount = 1,
		};
		if (vkAllocateCommandBuffers(context.device, &alloc_info, &command_buffer) == VK_SUCCESS &&
		    copySceneData(command_buffer, staging.buffer, vertex_size, index_size, images)) {
			const VkSubmitInfo submit = {
				.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
				.commandBufferCount = 1,
				.pCommandBuffers = &command_buffer,
			};
			uploaded = vkQueueSubmit(context.graphics_queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS &&
			           vkQueueWaitIdle(context.graphics_queue) == VK_SUCCESS;
		}
	}
	vkDestroyCommandPool(context.device, pool, nullptr);
	destroyMappedBuffer(staging);
	return uploaded;
}

bool createShadowMap() {
	auto& context = graphics::internal::context;
	VkFormatProperties properties{};
	vkGetPhysicalDeviceFormatProperties(context.physical_device, shadow_format, &properties);
	const VkFormatFeatureFlags required = VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
	if ((properties.optimalTilingFeatures & required) != required) {
		std::cerr << "Depth format for shadow mapping is not supported\n";
		return false;
	}
	const VkImageCreateInfo image_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = shadow_format,
		.extent = {shadow_map_size, shadow_map_size, 1},
		.mipLevels = 1,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
		.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
	};
	const VmaAllocationCreateInfo alloc_info = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
	if (vmaCreateImage(context.allocator, &image_info, &alloc_info,
	                   &g_shadow_map.image, &g_shadow_map.allocation, nullptr) != VK_SUCCESS) return false;
	const VkImageViewCreateInfo view_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = g_shadow_map.image,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = shadow_format,
		.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
	};
	if (vkCreateImageView(context.device, &view_info, nullptr, &g_shadow_map.view) != VK_SUCCESS) return false;
	const VkSamplerCreateInfo sampler_info = {
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_NEAREST,
		.minFilter = VK_FILTER_NEAREST,
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.compareEnable = VK_TRUE,
		.compareOp = VK_COMPARE_OP_LESS,
		.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE,
	};
	return vkCreateSampler(context.device, &sampler_info, nullptr, &g_shadow_map.sampler) == VK_SUCCESS;
}

bool createLightingDescriptor(VkDevice device) {
	const VkDescriptorSetLayoutBinding bindings[] = {
		{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
		{1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
		{2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, &g_shadow_map.sampler},
	};
	const VkDescriptorSetLayoutCreateInfo layout_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 3,
		.pBindings = bindings,
	};
	if (vkCreateDescriptorSetLayout(device, &layout_info, nullptr, &g_lighting_layout) != VK_SUCCESS) {
		return false;
	}
	const uint32_t count = static_cast<uint32_t>(g_textures.size());
	const VkDescriptorPoolSize pool_sizes[] = {
		{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, count},
		{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, count * 2},
	};
	const VkDescriptorPoolCreateInfo pool_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = count,
		.poolSizeCount = 2,
		.pPoolSizes = pool_sizes,
	};
	if (vkCreateDescriptorPool(device, &pool_info, nullptr, &g_lighting_pool) != VK_SUCCESS ||
	    !createMappedBuffer(VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, sizeof(LightingUniforms), g_lighting_uniforms)) {
		return false;
	}

	const VkDescriptorSetAllocateInfo alloc_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = g_lighting_pool,
		.descriptorSetCount = 1,
		.pSetLayouts = &g_lighting_layout,
	};
	const VkDescriptorBufferInfo buffer_info = {g_lighting_uniforms.buffer, 0, g_lighting_uniforms.size};
	for (Texture& texture : g_textures) {
		if (vkAllocateDescriptorSets(device, &alloc_info, &texture.descriptor_set) != VK_SUCCESS) {
			return false;
		}
		const VkDescriptorImageInfo image_info = {
			.sampler = texture.sampler,
			.imageView = texture.view,
			.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		};
		const VkDescriptorImageInfo shadow_info = {
			.sampler = g_shadow_map.sampler,
			.imageView = g_shadow_map.view,
			.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
		};
		const VkWriteDescriptorSet writes[] = {
			{
				.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
				.dstSet = texture.descriptor_set,
				.dstBinding = 0,
				.descriptorCount = 1,
				.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
				.pBufferInfo = &buffer_info,
			},
			{
				.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
				.dstSet = texture.descriptor_set,
				.dstBinding = 1,
				.descriptorCount = 1,
				.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
				.pImageInfo = &image_info,
			},
			{
				.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
				.dstSet = texture.descriptor_set,
				.dstBinding = 2,
				.descriptorCount = 1,
				.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
				.pImageInfo = &shadow_info,
			},
		};
		vkUpdateDescriptorSets(device, 3, writes, 0, nullptr);
	}
	return true;
}

Vec3 forwardDirection(const Mat4& rotation) {
	return {-rotation.m[8], -rotation.m[9], -rotation.m[10]};
}

Mat4 cameraRotation() {
	return Mat4::rotateY(g_camera_rotation[1] * deg_to_rad) *
	       Mat4::rotateX(g_camera_rotation[0] * deg_to_rad) *
	       Mat4::rotateZ(g_camera_rotation[2] * deg_to_rad);
}

void updateCamera(float dt) {
	const ImGuiIO& io = ImGui::GetIO();
	const ImGuiViewport* viewport = ImGui::GetMainViewport();
	const bool mouse_in_window = ImGui::IsMouseHoveringRect(
		viewport->Pos, ImVec2(viewport->Pos.x + viewport->Size.x, viewport->Pos.y + viewport->Size.y), false);
	const auto button = ImGuiMouseButton_Left;
	if (io.AppFocusLost || !mouse_in_window || !ImGui::IsMouseDown(button)) {
		g_camera_dragging = false;
	} else if (ImGui::IsMouseClicked(button)) {
		g_camera_dragging = !io.WantCaptureMouse;
	} else if (g_camera_dragging && !io.WantCaptureMouse && ImGui::IsMouseDragging(button)) {
		constexpr float degrees_per_pixel = 0.2f;
		g_camera_rotation[0] = std::clamp(g_camera_rotation[0] - io.MouseDelta.y * degrees_per_pixel, -89.0f, 89.0f);
		g_camera_rotation[1] = std::remainder(g_camera_rotation[1] - io.MouseDelta.x * degrees_per_pixel, 360.0f);
	}

	if (io.WantCaptureKeyboard || io.AppFocusLost) {
		return;
	}
	const int forward_input = ImGui::IsKeyDown(ImGuiKey_W) - ImGui::IsKeyDown(ImGuiKey_S);
	const int right_input = ImGui::IsKeyDown(ImGuiKey_D) - ImGui::IsKeyDown(ImGuiKey_A);
	if (forward_input == 0 && right_input == 0) {
		return;
	}

	const Mat4 rotation = cameraRotation();
	const Vec3 right = {rotation.m[0], rotation.m[1], rotation.m[2]};
	const Vec3 direction = normalize(forwardDirection(rotation) * static_cast<float>(forward_input) +
	                                 right * static_cast<float>(right_input));
	constexpr float move_speed = 3.0f;
	const Vec3 delta = direction * (move_speed * dt);
	g_camera_position[0] += delta.x;
	g_camera_position[1] += delta.y;
	g_camera_position[2] += delta.z;
}

Vec4 pack(const std::array<float, 3>& values, float fourth = 0.0f) {
	return {values[0], values[1], values[2], fourth};
}

bool createPipeline(VkDevice device, VkRenderPass render_pass, Pipeline& pipeline) {
	VkShaderModule vert_module = createShaderModule(device, SCENE_SHADER_DIR "/scene.vert.spv");
	VkShaderModule frag_module = createShaderModule(device, SCENE_SHADER_DIR "/scene.frag.spv");
	if (vert_module == VK_NULL_HANDLE || frag_module == VK_NULL_HANDLE) {
		if (vert_module != VK_NULL_HANDLE) vkDestroyShaderModule(device, vert_module, nullptr);
		if (frag_module != VK_NULL_HANDLE) vkDestroyShaderModule(device, frag_module, nullptr);
		return false;
	}

	const VkPipelineShaderStageCreateInfo stages[] = {
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_VERTEX_BIT,
			.module = vert_module,
			.pName = "main",
		},
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_FRAGMENT_BIT,
			.module = frag_module,
			.pName = "main",
		},
	};

	const VkVertexInputBindingDescription binding_desc = {
		.binding = 0,
		.stride = sizeof(Vertex),
		.inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
	};

	const VkVertexInputAttributeDescription attr_descs[] = {
		{
			.location = 0,
			.binding = 0,
			.format = VK_FORMAT_R32G32B32_SFLOAT,
			.offset = offsetof(Vertex, pos),
		},
		{
			.location = 1,
			.binding = 0,
			.format = VK_FORMAT_R32G32B32_SFLOAT,
			.offset = offsetof(Vertex, normal),
		},
		{
			.location = 2,
			.binding = 0,
			.format = VK_FORMAT_R32G32_SFLOAT,
			.offset = offsetof(Vertex, uv),
		},
	};

	const VkPipelineVertexInputStateCreateInfo vertex_input = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &binding_desc,
		.vertexAttributeDescriptionCount = 3,
		.pVertexAttributeDescriptions = attr_descs,
	};

	const VkViewport viewport = {
		.x = 0.0f,
		.y = 0.0f,
		.width = 1.0f,
		.height = 1.0f,
		.minDepth = 0.0f,
		.maxDepth = 1.0f,
	};

	const VkRect2D scissor = {
		.offset = {0, 0},
		.extent = {1, 1},
	};

	const VkPipelineViewportStateCreateInfo viewport_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.pViewports = &viewport,
		.scissorCount = 1,
		.pScissors = &scissor,
	};

	const VkPipelineMultisampleStateCreateInfo multisampling = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
		.sampleShadingEnable = VK_FALSE,
	};

	const VkPipelineDepthStencilStateCreateInfo depth_stencil = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE,
		.depthWriteEnable = VK_TRUE,
		.depthCompareOp = VK_COMPARE_OP_LESS,
		.depthBoundsTestEnable = VK_FALSE,
		.stencilTestEnable = VK_FALSE,
	};

	const VkPipelineColorBlendAttachmentState color_blend_attachment = {
		.blendEnable = VK_FALSE,
		.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
		                  VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
	};

	const VkPipelineColorBlendStateCreateInfo color_blending = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.logicOpEnable = VK_FALSE,
		.attachmentCount = 1,
		.pAttachments = &color_blend_attachment,
	};

	const VkDynamicState dynamic_states[] = {
		VK_DYNAMIC_STATE_VIEWPORT,
		VK_DYNAMIC_STATE_SCISSOR,
	};

	const VkPipelineDynamicStateCreateInfo dynamic_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = 2,
		.pDynamicStates = dynamic_states,
	};

	const VkPushConstantRange sampling_range = {
		.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
		.offset = 0,
		.size = sizeof(SamplingConstants),
	};
	const VkPipelineLayoutCreateInfo layout_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 1,
		.pSetLayouts = &g_lighting_layout,
		.pushConstantRangeCount = 1,
		.pPushConstantRanges = &sampling_range,
	};

	if (vkCreatePipelineLayout(device, &layout_info, nullptr, &pipeline.layout) != VK_SUCCESS) {
		vkDestroyShaderModule(device, frag_module, nullptr);
		vkDestroyShaderModule(device, vert_module, nullptr);
		return false;
	}

	const VkPipelineInputAssemblyStateCreateInfo assembly = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
		.primitiveRestartEnable = VK_FALSE,
	};

	const VkPipelineRasterizationStateCreateInfo rasterizer = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.depthClampEnable = VK_FALSE,
		.rasterizerDiscardEnable = VK_FALSE,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_BACK_BIT,
		.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
		.depthBiasEnable = VK_FALSE,
		.lineWidth = 1.0f,
	};

	const VkGraphicsPipelineCreateInfo pipeline_info = {
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.stageCount = 2,
		.pStages = stages,
		.pVertexInputState = &vertex_input,
		.pInputAssemblyState = &assembly,
		.pViewportState = &viewport_state,
		.pRasterizationState = &rasterizer,
		.pMultisampleState = &multisampling,
		.pDepthStencilState = &depth_stencil,
		.pColorBlendState = &color_blending,
		.pDynamicState = &dynamic_state,
		.layout = pipeline.layout,
		.renderPass = render_pass,
		.subpass = 0,
	};

	const VkResult result = vkCreateGraphicsPipelines(
		device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &pipeline.handle);

	vkDestroyShaderModule(device, frag_module, nullptr);
	vkDestroyShaderModule(device, vert_module, nullptr);

	return result == VK_SUCCESS;
}

bool createShadowPipeline(VkDevice device) {
	const VkShaderModule shader = createShaderModule(device, SCENE_SHADER_DIR "/shadow.vert.spv");
	if (shader == VK_NULL_HANDLE) return false;
	const VkPipelineShaderStageCreateInfo stage = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
		.stage = VK_SHADER_STAGE_VERTEX_BIT, .module = shader, .pName = "main",
	};
	const VkVertexInputBindingDescription binding = {0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
	const VkVertexInputAttributeDescription attribute = {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, pos)};
	const VkPipelineVertexInputStateCreateInfo vertex_input = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1, .pVertexBindingDescriptions = &binding,
		.vertexAttributeDescriptionCount = 1, .pVertexAttributeDescriptions = &attribute,
	};
	const VkPipelineInputAssemblyStateCreateInfo assembly = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
	};
	const VkPipelineViewportStateCreateInfo viewport = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1, .scissorCount = 1,
	};
	const VkPipelineRasterizationStateCreateInfo rasterizer = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE,
		.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE, .lineWidth = 1.0f,
	};
	const VkPipelineMultisampleStateCreateInfo multisampling = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
	};
	const VkPipelineDepthStencilStateCreateInfo depth = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE, .depthWriteEnable = VK_TRUE, .depthCompareOp = VK_COMPARE_OP_LESS,
	};
	const VkPipelineColorBlendStateCreateInfo blend = {.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
	const VkDynamicState states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
	const VkPipelineDynamicStateCreateInfo dynamic = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = 2, .pDynamicStates = states,
	};
	const VkPipelineRenderingCreateInfo rendering = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
		.depthAttachmentFormat = shadow_format,
	};
	const VkGraphicsPipelineCreateInfo info = {
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = &rendering,
		.stageCount = 1, .pStages = &stage, .pVertexInputState = &vertex_input,
		.pInputAssemblyState = &assembly, .pViewportState = &viewport, .pRasterizationState = &rasterizer,
		.pMultisampleState = &multisampling, .pDepthStencilState = &depth, .pColorBlendState = &blend,
		.pDynamicState = &dynamic, .layout = g_scene_pipeline.layout,
	};
	const VkResult result = vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &g_shadow_pipeline);
	vkDestroyShaderModule(device, shader, nullptr);
	return result == VK_SUCCESS;
}

void recordShadowPass(VkCommandBuffer command_buffer) {
	VkImageMemoryBarrier barrier = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.srcAccessMask = g_shadow_initialized ? VK_ACCESS_SHADER_READ_BIT : 0u,
		.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
		.oldLayout = g_shadow_initialized ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
		.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = g_shadow_map.image, .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
	};
	vkCmdPipelineBarrier(command_buffer,
		g_shadow_initialized ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
		VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
		0, 0, nullptr, 0, nullptr, 1, &barrier);
	g_shadow_initialized = true;
	const VkRenderingAttachmentInfo depth_attachment = {
		.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
		.imageView = g_shadow_map.view, .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
		.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
		.clearValue = {.depthStencil = {1.0f, 0}},
	};
	const VkRenderingInfo rendering = {
		.sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
		.renderArea = {{0, 0}, {shadow_map_size, shadow_map_size}}, .layerCount = 1,
		.pDepthAttachment = &depth_attachment,
	};
	vkCmdBeginRendering(command_buffer, &rendering);
	const VkViewport viewport = {0.0f, 0.0f, float(shadow_map_size), float(shadow_map_size), 0.0f, 1.0f};
	const VkRect2D scissor = {{0, 0}, {shadow_map_size, shadow_map_size}};
	vkCmdSetViewport(command_buffer, 0, 1, &viewport);
	vkCmdSetScissor(command_buffer, 0, 1, &scissor);
	vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, g_shadow_pipeline);
	const uint32_t model_offset = 0;
	vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, g_scene_pipeline.layout,
	                        0, 1, &g_textures[g_selected_texture].descriptor_set, 1, &model_offset);
	const VkDeviceSize offset = 0;
	vkCmdBindVertexBuffers(command_buffer, 0, 1, &g_vertex_buffer.buffer, &offset);
	vkCmdBindIndexBuffer(command_buffer, g_index_buffer.buffer, 0, VK_INDEX_TYPE_UINT32);
	g_sampling.is_floor = 0;
	vkCmdPushConstants(command_buffer, g_scene_pipeline.layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
	                   0, sizeof(g_sampling), &g_sampling);
	vkCmdDrawIndexed(command_buffer, g_index_count, 1, 0, 0, 0);
	g_sampling.is_floor = 1;
	vkCmdPushConstants(command_buffer, g_scene_pipeline.layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
	                   0, sizeof(g_sampling), &g_sampling);
	vkCmdDrawIndexed(command_buffer, 6, 1, g_index_count, 0, 0);
	vkCmdEndRendering(command_buffer);
	barrier.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
	barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
	barrier.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
	barrier.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
	vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
	                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

} // namespace

bool initialize() {
	auto& context = graphics::internal::context;

	std::vector<Vertex> vertices;
	std::vector<uint32_t> indices;
	buildTruncatedTetrahedron(vertices, indices);
	g_index_count = static_cast<uint32_t>(indices.size());
	const uint32_t first = static_cast<uint32_t>(vertices.size());
	const Vec3 normal = {0.0f, 1.0f, 0.0f};
	vertices.insert(vertices.end(), {
		{{-4.0f, -1.6f, -4.0f}, normal, {0.0f, 0.0f}},
		{{-4.0f, -1.6f,  4.0f}, normal, {0.0f, 1.0f}},
		{{ 4.0f, -1.6f,  4.0f}, normal, {1.0f, 1.0f}},
		{{ 4.0f, -1.6f, -4.0f}, normal, {1.0f, 0.0f}},
	});
	indices.insert(indices.end(), {first, first + 1, first + 2, first, first + 2, first + 3});

	if (!uploadSceneData(vertices, indices)) {
		std::cerr << "Failed to upload the mesh or albedo texture to the GPU\n";
		return false;
	}

	if (!createShadowMap()) {
		std::cerr << "Failed to create shadow map\n";
		return false;
	}

	if (!createLightingDescriptor(context.device)) {
		std::cerr << "Failed to create the lighting descriptor set\n";
		return false;
	}

	if (!createPipeline(context.device, context.render_pass, g_scene_pipeline)) {
		std::cerr << "Failed to create the scene graphics pipeline\n";
		return false;
	}

	if (!createShadowPipeline(context.device)) {
		std::cerr << "Failed to create the shadow pipeline\n";
		return false;
	}
	return true;
}

void shutdown() {
	auto& context = graphics::internal::context;
	vkQueueWaitIdle(context.graphics_queue);

	vkDestroyPipeline(context.device, g_shadow_pipeline, nullptr);
	g_shadow_pipeline = VK_NULL_HANDLE;
	vkDestroyPipeline(context.device, g_scene_pipeline.handle, nullptr);
	vkDestroyPipelineLayout(context.device, g_scene_pipeline.layout, nullptr);
	g_scene_pipeline = {};
	vkDestroyDescriptorPool(context.device, g_lighting_pool, nullptr);
	vkDestroyDescriptorSetLayout(context.device, g_lighting_layout, nullptr);
	g_lighting_pool = VK_NULL_HANDLE;
	g_lighting_layout = VK_NULL_HANDLE;

	vkDestroySampler(context.device, g_shadow_map.sampler, nullptr);
	vkDestroyImageView(context.device, g_shadow_map.view, nullptr);
	if (g_shadow_map.image != VK_NULL_HANDLE) vmaDestroyImage(context.allocator, g_shadow_map.image, g_shadow_map.allocation);
	g_shadow_map = {};
	g_shadow_initialized = false;
	destroyMappedBuffer(g_lighting_uniforms);
	for (Texture& texture : g_textures) {
		vkDestroySampler(context.device, texture.sampler, nullptr);
		vkDestroyImageView(context.device, texture.view, nullptr);
		vmaDestroyImage(context.allocator, texture.image, texture.allocation);
		texture = {};
	}
	vmaDestroyBuffer(context.allocator, g_index_buffer.buffer, g_index_buffer.allocation);
	vmaDestroyBuffer(context.allocator, g_vertex_buffer.buffer, g_vertex_buffer.allocation);
	g_index_buffer = {};
	g_vertex_buffer = {};
}

void update(double time) {
	const float dt = static_cast<float>(std::clamp(time - g_last_time, 0.0, 0.05));
	g_last_time = time;
	if (g_sampling_playing) {
		g_sampling.time = std::fmod(g_sampling.time + dt * g_sampling_speed, 20.0f * 3.14159265358979323846f);
	}

	if (g_rotation_playing) {
		// The X rotation has half the speed of Y, so both repeat after 720 degrees on Y.
		g_spin_angle_deg = std::remainder(g_spin_angle_deg + g_spin_speed_deg * dt, 720.0f);
	}

	ImGui::SetNextWindowSize(ImVec2(365.0f, 550.0f), ImGuiCond_FirstUseEver);
	if (ImGui::Begin("Computer Graphics - Variant 4")) {
		if (ImGui::CollapsingHeader("Object rotation", ImGuiTreeNodeFlags_DefaultOpen)) {
			ImGui::SliderFloat3("Object X / Y / Z (deg)", g_object_rotation.data(), -180.0f, 180.0f);
			if (ImGui::Button(g_rotation_playing ? "Pause rotation" : "Resume rotation")) {
				g_rotation_playing = !g_rotation_playing;
			}
			ImGui::SameLine();
			if (ImGui::Button("Reset orientation")) {
				g_object_rotation = {};
				g_spin_angle_deg = 0.0f;
			}
			ImGui::SliderFloat("Spin speed (deg/s)", &g_spin_speed_deg, -180.0f, 180.0f);
			ImGui::TextUnformatted("Arrows rotate the object. P switches projection.");
		}
		if (ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
			ImGui::DragFloat3("Position", g_camera_position.data(), 0.05f);
			ImGui::SliderFloat("Pitch (deg)", &g_camera_rotation[0], -89.0f, 89.0f, "%.0f", ImGuiSliderFlags_AlwaysClamp);
			ImGui::SliderFloat2("Yaw / roll (deg)", g_camera_rotation.data() + 1, -180.0f, 180.0f);
			ImGui::TextWrapped("WASD moves the camera. Left-drag the scene to look around.");
			ImGui::TextUnformatted(g_perspective ? "Perspective projection" : "Orthographic projection");
			if (g_perspective) {
				ImGui::SliderFloat("FOV (deg)", &g_fov_deg, 20.0f, 90.0f, "%.0f", ImGuiSliderFlags_AlwaysClamp);
			}
		}
		if (ImGui::CollapsingHeader("Material", ImGuiTreeNodeFlags_DefaultOpen)) {
			if (ImGui::BeginCombo("Albedo texture", texture_sources[g_selected_texture].name)) {
				for (size_t i = 0; i < texture_sources.size(); ++i) {
					const bool selected = static_cast<size_t>(g_selected_texture) == i;
					if (ImGui::Selectable(texture_sources[i].name, selected)) {
						g_selected_texture = static_cast<int>(i);
					}
					if (selected) {
						ImGui::SetItemDefaultFocus();
					}
				}
				ImGui::EndCombo();
			}
			ImGui::Checkbox("Animated texture sampling", &g_sampling_enabled);
			if (g_sampling_enabled) {
				ImGui::Checkbox("Play texture animation", &g_sampling_playing);
				ImGui::SliderFloat("Texture animation speed", &g_sampling_speed, 0.0f, 4.0f);
				ImGui::SliderFloat("Effect strength", &g_sampling.strength, 0.0f, 1.0f);
				ImGui::SliderFloat("Texture scale", &g_sampling.scale, 1.0f, 6.0f);
			}
			ImGui::ColorEdit3("Specular color", g_specular_color.data());
			ImGui::SliderFloat("Specular strength", &g_specular_strength, 0.0f, 2.0f);
			ImGui::SliderFloat("Shininess", &g_shininess, 1.0f, 256.0f, "%.0f", ImGuiSliderFlags_AlwaysClamp);
		}
		if (ImGui::CollapsingHeader("Shadow mapping", ImGuiTreeNodeFlags_DefaultOpen)) {
			ImGui::SliderFloat("Shadow coverage", &g_shadow_extent, 2.0f, 12.0f);
			ImGui::SliderFloat("Shadow bias", &g_shadow_bias, 0.0f, 0.02f, "%.5f");
		}
		if (ImGui::CollapsingHeader("Directional and ambient light", ImGuiTreeNodeFlags_DefaultOpen)) {
			ImGui::SliderFloat2("Light pitch / yaw", g_light_rotation.data(), -180.0f, 180.0f);
			ImGui::ColorEdit3("Light color", g_light_color.data());
			ImGui::SliderFloat("Light intensity", &g_light_intensity, 0.0f, 3.0f);
			ImGui::ColorEdit3("Ambient color", g_ambient_color.data());
			ImGui::SliderFloat("Ambient intensity", &g_ambient_intensity, 0.0f, 1.0f);
		}
	}
	ImGui::End();

	updateCamera(dt);

	if (!ImGui::GetIO().WantCaptureKeyboard) {
		if (ImGui::IsKeyPressed(ImGuiKey_P, false)) {
			g_perspective = !g_perspective;
		}
		const float rotation_step = 75.0f * dt;
		g_object_rotation[0] = std::remainder(g_object_rotation[0] + rotation_step *
			(ImGui::IsKeyDown(ImGuiKey_DownArrow) - ImGui::IsKeyDown(ImGuiKey_UpArrow)), 360.0f);
		g_object_rotation[1] = std::remainder(g_object_rotation[1] + rotation_step *
			(ImGui::IsKeyDown(ImGuiKey_RightArrow) - ImGui::IsKeyDown(ImGuiKey_LeftArrow)), 360.0f);
	}
}

bool render(const graphics::internal::FrameData& fd) {
	auto& context = graphics::internal::context;

	const float width = static_cast<float>(context.swapchain_extent.width);
	const float height = static_cast<float>(context.swapchain_extent.height);
	const float aspect = (height > 0.0f) ? (width / height) : 1.0f;

	const Vec3 eye = {g_camera_position[0], g_camera_position[1], g_camera_position[2]};
	const Mat4 camera_rotation = cameraRotation();
	const Vec3 forward = forwardDirection(camera_rotation);
	const Vec3 up = {camera_rotation.m[4], camera_rotation.m[5], camera_rotation.m[6]};
	const Mat4 view = Mat4::lookAt(eye, eye + forward, up);

	constexpr float ortho_half_height = 2.7f;
	const Mat4 projection = g_perspective
		? Mat4::perspective(g_fov_deg * deg_to_rad, aspect, 0.1f, 50.0f)
		: Mat4::ortho(-ortho_half_height * aspect, ortho_half_height * aspect,
		              -ortho_half_height, ortho_half_height, 0.1f, 50.0f);

	const Mat4 model = Mat4::rotateY((g_object_rotation[1] + g_spin_angle_deg) * deg_to_rad) *
	                   Mat4::rotateX((g_object_rotation[0] + 0.5f * g_spin_angle_deg) * deg_to_rad) *
	                   Mat4::rotateZ(g_object_rotation[2] * deg_to_rad);
	const Vec3 light_direction = forwardDirection(Mat4::rotateY(g_light_rotation[1] * deg_to_rad) *
	                                              Mat4::rotateX(g_light_rotation[0] * deg_to_rad));
	const Vec3 light_center = {0.0f, -0.5f, 0.0f};
	const Vec3 light_up = std::abs(light_direction.y) > 0.95f ? Vec3{0.0f, 0.0f, 1.0f} : Vec3{0.0f, 1.0f, 0.0f};
	const Mat4 light_view = Mat4::lookAt(light_center - light_direction * 12.0f, light_center, light_up);
	const Mat4 light_projection = Mat4::ortho(-g_shadow_extent, g_shadow_extent, -g_shadow_extent, g_shadow_extent, 0.1f, 25.0f);
	const LightingUniforms uniforms = {
		.view_projection = projection * view,
		.model = model,
		.light_view_projection = light_projection * light_view,
		.camera_position = pack(g_camera_position),
		.camera_forward = {forward.x, forward.y, forward.z, g_perspective ? 0.0f : 1.0f},
		.ambient = pack(g_ambient_color, g_ambient_intensity),
		.light_direction = {light_direction.x, light_direction.y, light_direction.z, 0.0f},
		.light_color = pack(g_light_color, g_light_intensity),
		.specular = {g_specular_color[0] * g_specular_strength,
		             g_specular_color[1] * g_specular_strength,
		             g_specular_color[2] * g_specular_strength, g_shininess},
		.shadow_params = {g_shadow_bias, 0.0f, 0.0f, 0.0f},
	};

	// prepare() already waited for the previous frame before we write the buffer.
	if (!uploadBuffer(g_lighting_uniforms, &uniforms)) {
		std::cerr << "Failed to upload lighting uniforms\n";
		return false;
	}

	if (vkResetCommandBuffer(fd.command_buffer, 0) != VK_SUCCESS) {
		std::cerr << "vkResetCommandBuffer failed for the scene\n";
		return false;
	}

	const VkCommandBufferBeginInfo begin_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};

	if (vkBeginCommandBuffer(fd.command_buffer, &begin_info) != VK_SUCCESS) {
		std::cerr << "vkBeginCommandBuffer failed for the scene\n";
		return false;
	}

	recordShadowPass(fd.command_buffer);

	const VkClearValue clear_values[] = {
		{ .color = {{0.05f, 0.05f, 0.08f, 1.0f}} },
		{ .depthStencil = {1.0f, 0} },
	};

	const VkRenderPassBeginInfo render_pass_begin = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = context.render_pass,
		.framebuffer = fd.framebuffer,
		.renderArea = { .extent = context.swapchain_extent },
		.clearValueCount = 2,
		.pClearValues = clear_values,
	};

	vkCmdBeginRenderPass(fd.command_buffer, &render_pass_begin, VK_SUBPASS_CONTENTS_INLINE);

	const VkViewport viewport = {
		.x = 0.0f,
		.y = 0.0f,
		.width = width,
		.height = height,
		.minDepth = 0.0f,
		.maxDepth = 1.0f,
	};

	const VkRect2D scissor = {
		.offset = {0, 0},
		.extent = context.swapchain_extent,
	};

	vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);
	vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);

	vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, g_scene_pipeline.handle);
	// The dynamic uniform buffer contains one model record at offset zero.
	const uint32_t model_offset = 0;
	vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, g_scene_pipeline.layout,
	                        0, 1, &g_textures[g_selected_texture].descriptor_set, 1, &model_offset);
	g_sampling.enabled = g_sampling_enabled ? 1u : 0u;
	g_sampling.is_floor = 0;
	vkCmdPushConstants(fd.command_buffer, g_scene_pipeline.layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
	                    0, sizeof(g_sampling), &g_sampling);

	const VkDeviceSize offset = 0;
	vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &g_vertex_buffer.buffer, &offset);
	vkCmdBindIndexBuffer(fd.command_buffer, g_index_buffer.buffer, 0, VK_INDEX_TYPE_UINT32);
	vkCmdDrawIndexed(fd.command_buffer, g_index_count, 1, 0, 0, 0);
	g_sampling.is_floor = 1;
	vkCmdPushConstants(fd.command_buffer, g_scene_pipeline.layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
	                    0, sizeof(g_sampling), &g_sampling);
	vkCmdDrawIndexed(fd.command_buffer, 6, 1, g_index_count, 0, 0);

	vkCmdEndRenderPass(fd.command_buffer);
	if (vkEndCommandBuffer(fd.command_buffer) != VK_SUCCESS) {
		std::cerr << "vkEndCommandBuffer failed for the scene\n";
		return false;
	}
	return true;
}

} // namespace application
