#version 450

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUV;

layout(set = 0, binding = 0, std140) uniform Lighting {
    mat4 viewProjection;
    mat4 model;
    mat4 lightViewProjection;
    vec4 cameraPosition;
    vec4 cameraForward;
    vec4 ambient;
    vec4 lightDirection;
    vec4 lightColor;
    vec4 specular;
    vec4 shadowParams;
} lighting;

layout(push_constant) uniform Sampling {
    float time;
    float strength;
    float scale;
    uint enabled;
    uint isFloor;
} sampling;

layout(location = 0) out vec3 worldPosition;
layout(location = 1) flat out vec3 worldNormal;
layout(location = 2) out vec2 uv;

void main() {
    vec4 position = sampling.isFloor != 0u ? vec4(inPosition, 1.0) : lighting.model * vec4(inPosition, 1.0);
    gl_Position = lighting.viewProjection * position;
    worldPosition = position.xyz;
    // The model matrix only rotates the object, so it also rotates its normals.
    worldNormal = sampling.isFloor != 0u ? inNormal : mat3(lighting.model) * inNormal;
    uv = inUV;
}
