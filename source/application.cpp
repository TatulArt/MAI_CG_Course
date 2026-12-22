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
	Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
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

	static Mat4 translate(const Vec3& t) {
		Mat4 r = identity();
		r.m[12] = t.x;
		r.m[13] = t.y;
		r.m[14] = t.z;
		return r;
	}

	static Mat4 scale(const Vec3& s) {
		Mat4 r = identity();
		r.m[0] = s.x;
		r.m[5] = s.y;
		r.m[10] = s.z;
		return r;
	}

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
	Vec3 color;
};

struct PushConstants {
	Mat4 mvp;
	Vec3 tint_color;
	uint32_t is_wireframe = 0;
};

enum class ProjectionMode {
	Perspective = 0,
	Orthographic = 1,
};

enum class FaceDisplayMode {
	SolidAndEdges = 0,
	SolidOnly = 1,
	WireframeOnly = 2,
};

// Base manual transform (DoD #2)
std::array<float, 3> g_position = {0.0f, 0.0f, 0.0f};
std::array<float, 3> g_rotation_deg = {0.0f, 0.0f, 0.0f};
std::array<float, 3> g_scale = {1.0f, 1.0f, 1.0f};

// Projection mode (DoD #1)
int g_projection_mode = static_cast<int>(ProjectionMode::Perspective);
float g_fov_deg = 45.0f;
float g_ortho_half_height = 3.2f;

// Face display mode
int g_face_display_mode = static_cast<int>(FaceDisplayMode::SolidAndEdges);

// Trajectory & animation parameters (DoD #3)
bool g_animation_playing = true;
float g_animation_speed = 1.0f;
float g_trajectory_radius = 1.1f;
float g_trajectory_freq = 1.0f;
float g_spin_speed_deg = 45.0f;
float g_sim_time = 0.0f;
double g_last_wall_time = 0.0;
bool g_has_last_wall_time = false;

// Tint color multiplied by procedural vertex color (DoD #4 & #5)
float g_tint_color[3] = {1.0f, 1.0f, 1.0f};

// Vulkan resources for drawing the truncated tetrahedron
VkPipelineLayout g_pipeline_layout = VK_NULL_HANDLE;
VkPipeline g_solid_pipeline = VK_NULL_HANDLE;
VkPipeline g_wire_pipeline = VK_NULL_HANDLE;

VkBuffer g_vertex_buffer = VK_NULL_HANDLE;
VmaAllocation g_vertex_allocation = VK_NULL_HANDLE;

VkBuffer g_face_index_buffer = VK_NULL_HANDLE;
VmaAllocation g_face_index_allocation = VK_NULL_HANDLE;
uint32_t g_face_index_count = 0;

VkBuffer g_edge_index_buffer = VK_NULL_HANDLE;
VmaAllocation g_edge_index_allocation = VK_NULL_HANDLE;
uint32_t g_edge_index_count = 0;

Vec3 computeLocalVertexColor(const Vec3& pos) {
	return {0.58f + 0.40f * pos.x, 0.58f + 0.40f * pos.y, 0.58f + 0.40f * pos.z};
}

void appendFaceTriangle(
	uint32_t a,
	uint32_t b,
	uint32_t c,
	const Vec3& outward_hint,
	const std::vector<Vertex>& vertices,
	std::vector<uint32_t>& out_indices)
{
	const Vec3& origin = vertices[a].pos;
	const Vec3 normal = cross(vertices[b].pos - origin, vertices[c].pos - origin);
	if (dot(normal, outward_hint) < 0.0f) {
		std::swap(b, c);
	}
	out_indices.insert(out_indices.end(), {a, b, c});
}

void buildTruncatedTetrahedron(
	std::vector<Vertex>& out_vertices,
	std::vector<uint32_t>& out_face_indices,
	std::vector<uint32_t>& out_edge_indices)
{
	out_vertices.clear();
	out_face_indices.clear();
	out_edge_indices.clear();

	const std::array<Vec3, 4> tet = {
		Vec3{ 1.0f,  1.0f,  1.0f},
		Vec3{ 1.0f, -1.0f, -1.0f},
		Vec3{-1.0f,  1.0f, -1.0f},
		Vec3{-1.0f, -1.0f,  1.0f},
	};

	// Each directed edge contributes the cut point nearest its starting corner.
	std::array<std::array<uint32_t, 4>, 4> cut_indices{};
	for (size_t from = 0; from < tet.size(); ++from) {
		for (size_t to = 0; to < tet.size(); ++to) {
			if (from == to) {
				continue;
			}
			const Vec3 pos = tet[from] * (2.0f / 3.0f) + tet[to] * (1.0f / 3.0f);
			cut_indices[from][to] = static_cast<uint32_t>(out_vertices.size());
			out_vertices.push_back({pos, computeLocalVertexColor(pos)});
		}
	}

	// The four cuts contribute 12 edges. The six remaining edges are the
	// middle thirds of the original tetrahedron edges.
	for (size_t corner = 0; corner < tet.size(); ++corner) {
		std::array<uint32_t, 3> tri{};
		size_t vertex = 0;
		for (size_t other = 0; other < tet.size(); ++other) {
			if (corner != other) {
				tri[vertex++] = cut_indices[corner][other];
			}
			if (corner < other) {
				out_edge_indices.insert(out_edge_indices.end(),
				                        {cut_indices[corner][other], cut_indices[other][corner]});
			}
		}

		appendFaceTriangle(tri[0], tri[1], tri[2], tet[corner], out_vertices, out_face_indices);
		out_edge_indices.insert(out_edge_indices.end(), {tri[0], tri[1], tri[1], tri[2], tri[2], tri[0]});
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
		for (size_t k = 1; k + 1 < hex.size(); ++k) {
			appendFaceTriangle(hex[0], hex[k], hex[k + 1], outward_hint, out_vertices, out_face_indices);
		}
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

bool createBufferWithData(
	VmaAllocator allocator,
	VkBufferUsageFlags usage,
	const void* data,
	VkDeviceSize size,
	VkBuffer& out_buffer,
	VmaAllocation& out_allocation)
{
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
	if (vmaCreateBuffer(allocator, &buffer_info, &alloc_info, &out_buffer, &out_allocation, &info) != VK_SUCCESS) {
		return false;
	}

	std::memcpy(info.pMappedData, data, static_cast<size_t>(size));
	return vmaFlushAllocation(allocator, out_allocation, 0, size) == VK_SUCCESS;
}

bool createPipelines(VkDevice device, VkRenderPass render_pass) {
	VkShaderModule vert_module = createShaderModule(device, LAB1_SHADER_DIR "/lab1.vert.spv");
	VkShaderModule frag_module = createShaderModule(device, LAB1_SHADER_DIR "/lab1.frag.spv");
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
			.offset = offsetof(Vertex, color),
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
		.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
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

	const VkPushConstantRange push_constant_range = {
		.stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
		.offset = 0,
		.size = sizeof(PushConstants),
	};

	const VkPipelineLayoutCreateInfo layout_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 0,
		.pSetLayouts = nullptr,
		.pushConstantRangeCount = 1,
		.pPushConstantRanges = &push_constant_range,
	};

	if (vkCreatePipelineLayout(device, &layout_info, nullptr, &g_pipeline_layout) != VK_SUCCESS) {
		vkDestroyShaderModule(device, frag_module, nullptr);
		vkDestroyShaderModule(device, vert_module, nullptr);
		return false;
	}

	const VkPipelineInputAssemblyStateCreateInfo solid_assembly = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
		.primitiveRestartEnable = VK_FALSE,
	};

	const VkPipelineRasterizationStateCreateInfo solid_rasterizer = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.depthClampEnable = VK_FALSE,
		.rasterizerDiscardEnable = VK_FALSE,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_BACK_BIT,
		.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
		.depthBiasEnable = VK_TRUE,
		.depthBiasConstantFactor = 1.0f,
		.depthBiasClamp = 0.0f,
		.depthBiasSlopeFactor = 1.0f,
		.lineWidth = 1.0f,
	};

	const VkGraphicsPipelineCreateInfo solid_pipeline_info = {
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.stageCount = 2,
		.pStages = stages,
		.pVertexInputState = &vertex_input,
		.pInputAssemblyState = &solid_assembly,
		.pViewportState = &viewport_state,
		.pRasterizationState = &solid_rasterizer,
		.pMultisampleState = &multisampling,
		.pDepthStencilState = &depth_stencil,
		.pColorBlendState = &color_blending,
		.pDynamicState = &dynamic_state,
		.layout = g_pipeline_layout,
		.renderPass = render_pass,
		.subpass = 0,
	};

	const VkResult solid_res = vkCreateGraphicsPipelines(
		device, VK_NULL_HANDLE, 1, &solid_pipeline_info, nullptr, &g_solid_pipeline);

	const VkPipelineInputAssemblyStateCreateInfo wire_assembly = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST,
		.primitiveRestartEnable = VK_FALSE,
	};

	const VkPipelineRasterizationStateCreateInfo wire_rasterizer = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.depthClampEnable = VK_FALSE,
		.rasterizerDiscardEnable = VK_FALSE,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_NONE,
		.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
		.depthBiasEnable = VK_FALSE,
		.lineWidth = 1.0f,
	};

	const VkGraphicsPipelineCreateInfo wire_pipeline_info = {
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.stageCount = 2,
		.pStages = stages,
		.pVertexInputState = &vertex_input,
		.pInputAssemblyState = &wire_assembly,
		.pViewportState = &viewport_state,
		.pRasterizationState = &wire_rasterizer,
		.pMultisampleState = &multisampling,
		.pDepthStencilState = &depth_stencil,
		.pColorBlendState = &color_blending,
		.pDynamicState = &dynamic_state,
		.layout = g_pipeline_layout,
		.renderPass = render_pass,
		.subpass = 0,
	};

	const VkResult wire_res = vkCreateGraphicsPipelines(
		device, VK_NULL_HANDLE, 1, &wire_pipeline_info, nullptr, &g_wire_pipeline);

	vkDestroyShaderModule(device, frag_module, nullptr);
	vkDestroyShaderModule(device, vert_module, nullptr);

	return solid_res == VK_SUCCESS && wire_res == VK_SUCCESS;
}

} // namespace

bool initialize() {
	auto& context = graphics::internal::context;

	std::vector<Vertex> vertices;
	std::vector<uint32_t> face_indices;
	std::vector<uint32_t> edge_indices;
	buildTruncatedTetrahedron(vertices, face_indices, edge_indices);

	g_face_index_count = static_cast<uint32_t>(face_indices.size());
	g_edge_index_count = static_cast<uint32_t>(edge_indices.size());

	const VkDeviceSize vb_size = sizeof(Vertex) * vertices.size();
	const VkDeviceSize fib_size = sizeof(uint32_t) * face_indices.size();
	const VkDeviceSize eib_size = sizeof(uint32_t) * edge_indices.size();

	if (!createBufferWithData(
			context.allocator,
			VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
			vertices.data(),
			vb_size,
			g_vertex_buffer,
			g_vertex_allocation)) {
		std::cerr << "Failed to create vertex buffer\n";
		return false;
	}

	if (!createBufferWithData(
			context.allocator,
			VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
			face_indices.data(),
			fib_size,
			g_face_index_buffer,
			g_face_index_allocation)) {
		std::cerr << "Failed to create face index buffer\n";
		return false;
	}

	if (!createBufferWithData(
			context.allocator,
			VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
			edge_indices.data(),
			eib_size,
			g_edge_index_buffer,
			g_edge_index_allocation)) {
		std::cerr << "Failed to create edge index buffer\n";
		return false;
	}

	if (!createPipelines(context.device, context.render_pass)) {
		std::cerr << "Failed to create graphics pipelines\n";
		return false;
	}

	return true;
}

void shutdown() {
	auto& context = graphics::internal::context;
	vkQueueWaitIdle(context.graphics_queue);

	if (g_wire_pipeline != VK_NULL_HANDLE) {
		vkDestroyPipeline(context.device, g_wire_pipeline, nullptr);
		g_wire_pipeline = VK_NULL_HANDLE;
	}
	if (g_solid_pipeline != VK_NULL_HANDLE) {
		vkDestroyPipeline(context.device, g_solid_pipeline, nullptr);
		g_solid_pipeline = VK_NULL_HANDLE;
	}
	if (g_pipeline_layout != VK_NULL_HANDLE) {
		vkDestroyPipelineLayout(context.device, g_pipeline_layout, nullptr);
		g_pipeline_layout = VK_NULL_HANDLE;
	}
	if (g_edge_index_buffer != VK_NULL_HANDLE) {
		vmaDestroyBuffer(context.allocator, g_edge_index_buffer, g_edge_index_allocation);
		g_edge_index_buffer = VK_NULL_HANDLE;
	}
	if (g_face_index_buffer != VK_NULL_HANDLE) {
		vmaDestroyBuffer(context.allocator, g_face_index_buffer, g_face_index_allocation);
		g_face_index_buffer = VK_NULL_HANDLE;
	}
	if (g_vertex_buffer != VK_NULL_HANDLE) {
		vmaDestroyBuffer(context.allocator, g_vertex_buffer, g_vertex_allocation);
		g_vertex_buffer = VK_NULL_HANDLE;
	}
}

void update(double time) {
	if (!g_has_last_wall_time) {
		g_last_wall_time = time;
		g_has_last_wall_time = true;
	}
	const float dt = static_cast<float>(std::max(0.0, time - g_last_wall_time));
	g_last_wall_time = time;

	if (g_animation_playing) {
		g_sim_time += dt * g_animation_speed;
	}

	ImGui::Begin("Lab 1 - Var 4 (Truncated Tetrahedron)");

	// Face display mode
	ImGui::Text("Faces Display");
	ImGui::RadioButton("Solid + Edges", &g_face_display_mode, static_cast<int>(FaceDisplayMode::SolidAndEdges));
	ImGui::RadioButton("Solid Faces Only", &g_face_display_mode, static_cast<int>(FaceDisplayMode::SolidOnly));
	ImGui::RadioButton("Wireframe Only", &g_face_display_mode, static_cast<int>(FaceDisplayMode::WireframeOnly));

	ImGui::Separator();

	// 1. Projection switcher
	ImGui::Text("Projection");
	ImGui::RadioButton("Perspective", &g_projection_mode, static_cast<int>(ProjectionMode::Perspective));
	ImGui::SameLine();
	ImGui::RadioButton("Orthographic", &g_projection_mode, static_cast<int>(ProjectionMode::Orthographic));

	if (g_projection_mode == static_cast<int>(ProjectionMode::Perspective)) {
		ImGui::SliderFloat("FOV (deg)", &g_fov_deg, 20.0f, 90.0f);
	} else {
		ImGui::SliderFloat("Ortho Half-Height", &g_ortho_half_height, 1.0f, 8.0f);
	}

	ImGui::Separator();

	// 2. Base affine transforms
	ImGui::Text("Base Transform");
	ImGui::DragFloat3("Position", g_position.data(), 0.05f, -5.0f, 5.0f);
	ImGui::DragFloat3("Rotation (deg)", g_rotation_deg.data(), 1.0f, -180.0f, 180.0f);
	ImGui::DragFloat3("Scale", g_scale.data(), 0.02f, 0.1f, 3.0f);

	ImGui::Separator();

	// 3. Trajectory & animation controls
	ImGui::Text("Trajectory & Animation");
	if (ImGui::Button(g_animation_playing ? "Pause" : "Play")) {
		g_animation_playing = !g_animation_playing;
	}
	ImGui::SameLine();
	if (ImGui::Button("Reset All")) {
		g_projection_mode = static_cast<int>(ProjectionMode::Perspective);
		g_fov_deg = 45.0f;
		g_ortho_half_height = 3.2f;
		g_face_display_mode = static_cast<int>(FaceDisplayMode::SolidAndEdges);
		g_animation_playing = true;
		g_animation_speed = 1.0f;
		g_trajectory_radius = 1.1f;
		g_trajectory_freq = 1.0f;
		g_spin_speed_deg = 45.0f;
		g_sim_time = 0.0f;
		g_position = {0.0f, 0.0f, 0.0f};
		g_rotation_deg = {0.0f, 0.0f, 0.0f};
		g_scale = {1.0f, 1.0f, 1.0f};
		g_tint_color[0] = 1.0f;
		g_tint_color[1] = 1.0f;
		g_tint_color[2] = 1.0f;
	}

	ImGui::SliderFloat("Animation Speed", &g_animation_speed, 0.0f, 4.0f);
	ImGui::SliderFloat("Trajectory Radius", &g_trajectory_radius, 0.0f, 2.5f);
	ImGui::SliderFloat("Trajectory Freq", &g_trajectory_freq, 0.1f, 4.0f);
	ImGui::SliderFloat("Spin Speed (deg/s)", &g_spin_speed_deg, -180.0f, 180.0f);

	ImGui::Separator();

	// 4 & 5. Tint color multiplied by procedural local vertex color
	ImGui::Text("Color (Multiplied with Local Vertex Color)");
	ImGui::ColorEdit3("Tint Color", g_tint_color);

	ImGui::End();
}

bool render(const graphics::internal::FrameData& fd) {
	auto& context = graphics::internal::context;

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

	const float width = static_cast<float>(context.swapchain_extent.width);
	const float height = static_cast<float>(context.swapchain_extent.height);
	const float aspect = (height > 0.0f) ? (width / height) : 1.0f;

	const float deg_to_rad = 3.14159265358979323846f / 180.0f;
	const float w = g_sim_time * g_trajectory_freq;

	const Vec3 traj_offset = {
		g_trajectory_radius * std::cos(w),
		g_trajectory_radius * 0.65f * std::sin(2.0f * w),
		g_trajectory_radius * 0.5f * std::sin(w),
	};

	const Vec3 total_pos = Vec3{g_position[0], g_position[1], g_position[2]} + traj_offset;
	const float extra_spin_rad = g_sim_time * g_spin_speed_deg * deg_to_rad;

	const Mat4 model =
		Mat4::translate(total_pos) *
		Mat4::rotateY(g_rotation_deg[1] * deg_to_rad + extra_spin_rad) *
		Mat4::rotateX(g_rotation_deg[0] * deg_to_rad + extra_spin_rad * 0.5f) *
		Mat4::rotateZ(g_rotation_deg[2] * deg_to_rad) *
		Mat4::scale({g_scale[0], g_scale[1], g_scale[2]});

	const Mat4 view = Mat4::lookAt(
		{0.0f, 0.0f, 6.5f},
		{0.0f, 0.0f, 0.0f},
		{0.0f, 1.0f, 0.0f});

	const Mat4 proj = (g_projection_mode == static_cast<int>(ProjectionMode::Perspective))
		? Mat4::perspective(g_fov_deg * deg_to_rad, aspect, 0.1f, 50.0f)
		: Mat4::ortho(-g_ortho_half_height * aspect, g_ortho_half_height * aspect,
		              -g_ortho_half_height, g_ortho_half_height, 0.1f, 50.0f);

	const Mat4 mvp = proj * view * model;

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

	const VkDeviceSize offset = 0;
	vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &g_vertex_buffer, &offset);

	const auto mode = static_cast<FaceDisplayMode>(g_face_display_mode);

	if (mode == FaceDisplayMode::SolidAndEdges || mode == FaceDisplayMode::SolidOnly) {
		PushConstants solid_pc{
			.mvp = mvp,
			.tint_color = {g_tint_color[0], g_tint_color[1], g_tint_color[2]},
			.is_wireframe = 0,
		};
		vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, g_solid_pipeline);
		vkCmdBindIndexBuffer(fd.command_buffer, g_face_index_buffer, 0, VK_INDEX_TYPE_UINT32);
		vkCmdPushConstants(fd.command_buffer, g_pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(PushConstants), &solid_pc);
		vkCmdDrawIndexed(fd.command_buffer, g_face_index_count, 1, 0, 0, 0);
	}

	if (mode == FaceDisplayMode::SolidAndEdges || mode == FaceDisplayMode::WireframeOnly) {
		PushConstants wire_pc{
			.mvp = mvp,
			.tint_color = {g_tint_color[0], g_tint_color[1], g_tint_color[2]},
			.is_wireframe = 1,
		};
		vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, g_wire_pipeline);
		vkCmdBindIndexBuffer(fd.command_buffer, g_edge_index_buffer, 0, VK_INDEX_TYPE_UINT32);
		vkCmdPushConstants(fd.command_buffer, g_pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(PushConstants), &wire_pc);
		vkCmdDrawIndexed(fd.command_buffer, g_edge_index_count, 1, 0, 0, 0);
	}

	vkCmdEndRenderPass(fd.command_buffer);
	if (vkEndCommandBuffer(fd.command_buffer) != VK_SUCCESS) {
		std::cerr << "vkEndCommandBuffer failed for the scene\n";
		return false;
	}
	return true;
}

} // namespace application
