#include "application.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

#include <imgui.h>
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
};

using Vec4 = std::array<float, 4>;

struct alignas(16) LightingUniforms {
	Mat4 view_projection;
	Mat4 model;
	Vec4 camera_position;
	Vec4 camera_forward;
	Vec4 ambient;
	Vec4 light_direction;
	Vec4 light_color;
	Vec4 albedo;
	Vec4 specular;
};

static_assert(sizeof(Mat4) == 64);
static_assert(sizeof(LightingUniforms) == 240 && offsetof(LightingUniforms, camera_position) == 128);

struct MappedBuffer {
	VkBuffer buffer = VK_NULL_HANDLE;
	VmaAllocation allocation = VK_NULL_HANDLE;
	void* data = nullptr;
	VkDeviceSize size = 0;
};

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

std::array<float, 3> g_camera_position = {2.7f, 1.8f, 5.6f};
std::array<float, 3> g_camera_rotation = {-16.0f, 26.0f, 0.0f};
float g_fov_deg = 45.0f;
std::array<float, 3> g_albedo = {0.35f, 0.65f, 0.8f};
std::array<float, 3> g_specular_color = {1.0f, 1.0f, 1.0f};
float g_specular_strength = 0.5f;
float g_shininess = 32.0f;
std::array<float, 3> g_ambient_color = {1.0f, 1.0f, 1.0f};
float g_ambient_intensity = 0.24f;
std::array<float, 3> g_light_color = {1.0f, 1.0f, 1.0f};
std::array<float, 2> g_light_rotation = {-30.0f, 30.0f};
float g_light_intensity = 0.8f;

Pipeline g_scene_pipeline;
VkDescriptorSetLayout g_lighting_layout = VK_NULL_HANDLE;
VkDescriptorPool g_lighting_pool = VK_NULL_HANDLE;
VkDescriptorSet g_lighting_set = VK_NULL_HANDLE;
MappedBuffer g_lighting_uniforms;
MappedBuffer g_vertex_buffer;
MappedBuffer g_index_buffer;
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
	const Vec3 normal = normalize(cross(positions[corners[1]] - origin, positions[corners[2]] - origin));
	const bool reversed = dot(normal, outward_hint) < 0.0f;

	// Each face gets separate vertices so the normal stays constant across it.
	const uint32_t first = static_cast<uint32_t>(vertices.size());
	for (uint32_t corner : corners) {
		vertices.push_back({positions[corner], reversed ? normal * -1.0f : normal});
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

bool createLightingDescriptor(VkDevice device) {
	const VkDescriptorSetLayoutBinding binding = {
		.binding = 0,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.descriptorCount = 1,
		.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
	};
	const VkDescriptorSetLayoutCreateInfo layout_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 1,
		.pBindings = &binding,
	};
	if (vkCreateDescriptorSetLayout(device, &layout_info, nullptr, &g_lighting_layout) != VK_SUCCESS) {
		return false;
	}

	const VkDescriptorPoolSize pool_size = {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1};
	const VkDescriptorPoolCreateInfo pool_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = 1,
		.poolSizeCount = 1,
		.pPoolSizes = &pool_size,
	};
	if (vkCreateDescriptorPool(device, &pool_info, nullptr, &g_lighting_pool) != VK_SUCCESS) {
		return false;
	}

	const VkDescriptorSetAllocateInfo alloc_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = g_lighting_pool,
		.descriptorSetCount = 1,
		.pSetLayouts = &g_lighting_layout,
	};
	if (vkAllocateDescriptorSets(device, &alloc_info, &g_lighting_set) != VK_SUCCESS ||
	    !createMappedBuffer(VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, sizeof(LightingUniforms), g_lighting_uniforms)) {
		return false;
	}

	const VkDescriptorBufferInfo buffer_info = {
		.buffer = g_lighting_uniforms.buffer,
		.offset = 0,
		.range = g_lighting_uniforms.size,
	};
	const VkWriteDescriptorSet write = {
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstSet = g_lighting_set,
		.dstBinding = 0,
		.descriptorCount = 1,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.pBufferInfo = &buffer_info,
	};
	vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
	return true;
}

Vec3 forwardDirection(const Mat4& rotation) {
	return {-rotation.m[8], -rotation.m[9], -rotation.m[10]};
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
	};

	const VkPipelineVertexInputStateCreateInfo vertex_input = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &binding_desc,
		.vertexAttributeDescriptionCount = 2,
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

	const VkPipelineLayoutCreateInfo layout_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 1,
		.pSetLayouts = &g_lighting_layout,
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

} // namespace

bool initialize() {
	auto& context = graphics::internal::context;

	std::vector<Vertex> vertices;
	std::vector<uint32_t> indices;
	buildTruncatedTetrahedron(vertices, indices);
	g_index_count = static_cast<uint32_t>(indices.size());

	if (!createMappedBuffer(VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vertices.size() * sizeof(Vertex), g_vertex_buffer) ||
	    !uploadBuffer(g_vertex_buffer, vertices.data()) ||
	    !createMappedBuffer(VK_BUFFER_USAGE_INDEX_BUFFER_BIT, indices.size() * sizeof(uint32_t), g_index_buffer) ||
	    !uploadBuffer(g_index_buffer, indices.data())) {
		std::cerr << "Failed to upload the truncated tetrahedron mesh\n";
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

	return true;
}

void shutdown() {
	auto& context = graphics::internal::context;
	vkQueueWaitIdle(context.graphics_queue);

	vkDestroyPipeline(context.device, g_scene_pipeline.handle, nullptr);
	vkDestroyPipelineLayout(context.device, g_scene_pipeline.layout, nullptr);
	g_scene_pipeline = {};
	vkDestroyDescriptorPool(context.device, g_lighting_pool, nullptr);
	vkDestroyDescriptorSetLayout(context.device, g_lighting_layout, nullptr);
	g_lighting_pool = VK_NULL_HANDLE;
	g_lighting_layout = VK_NULL_HANDLE;
	g_lighting_set = VK_NULL_HANDLE;

	destroyMappedBuffer(g_lighting_uniforms);
	destroyMappedBuffer(g_index_buffer);
	destroyMappedBuffer(g_vertex_buffer);
}

void update(double time) {
	const float dt = static_cast<float>(std::clamp(time - g_last_time, 0.0, 0.05));
	g_last_time = time;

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
			ImGui::SliderFloat3("Pitch / yaw / roll", g_camera_rotation.data(), -180.0f, 180.0f);
			ImGui::TextUnformatted(g_perspective ? "Perspective projection" : "Orthographic projection");
			if (g_perspective) {
				ImGui::SliderFloat("FOV (deg)", &g_fov_deg, 20.0f, 90.0f, "%.0f", ImGuiSliderFlags_AlwaysClamp);
			}
		}
		if (ImGui::CollapsingHeader("Material", ImGuiTreeNodeFlags_DefaultOpen)) {
			ImGui::ColorEdit3("Albedo", g_albedo.data());
			ImGui::ColorEdit3("Specular color", g_specular_color.data());
			ImGui::SliderFloat("Specular strength", &g_specular_strength, 0.0f, 2.0f);
			ImGui::SliderFloat("Shininess", &g_shininess, 1.0f, 256.0f, "%.0f", ImGuiSliderFlags_AlwaysClamp);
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
	const Mat4 camera_rotation = Mat4::rotateY(g_camera_rotation[1] * deg_to_rad) *
	                             Mat4::rotateX(g_camera_rotation[0] * deg_to_rad) *
	                             Mat4::rotateZ(g_camera_rotation[2] * deg_to_rad);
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
	const LightingUniforms uniforms = {
		.view_projection = projection * view,
		.model = model,
		.camera_position = pack(g_camera_position),
		.camera_forward = {forward.x, forward.y, forward.z, g_perspective ? 0.0f : 1.0f},
		.ambient = pack(g_ambient_color, g_ambient_intensity),
		.light_direction = {light_direction.x, light_direction.y, light_direction.z, 0.0f},
		.light_color = pack(g_light_color, g_light_intensity),
		.albedo = pack(g_albedo, g_shininess),
		.specular = pack(g_specular_color, g_specular_strength),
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
	vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, g_scene_pipeline.layout,
	                        0, 1, &g_lighting_set, 0, nullptr);

	const VkDeviceSize offset = 0;
	vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &g_vertex_buffer.buffer, &offset);
	vkCmdBindIndexBuffer(fd.command_buffer, g_index_buffer.buffer, 0, VK_INDEX_TYPE_UINT32);
	vkCmdDrawIndexed(fd.command_buffer, g_index_count, 1, 0, 0, 0);

	vkCmdEndRenderPass(fd.command_buffer);
	if (vkEndCommandBuffer(fd.command_buffer) != VK_SUCCESS) {
		std::cerr << "vkEndCommandBuffer failed for the scene\n";
		return false;
	}
	return true;
}

} // namespace application
