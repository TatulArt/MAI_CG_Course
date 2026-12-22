#version 450

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;

layout(set = 0, binding = 0, std140) uniform Lighting {
    mat4 viewProjection;
    mat4 model;
    vec4 cameraPosition;
    vec4 cameraForward;
    vec4 ambient;
    vec4 lightDirection;
    vec4 lightColor;
    vec4 albedo;
    vec4 specular;
} lighting;

layout(location = 0) out vec3 worldPosition;
layout(location = 1) flat out vec3 worldNormal;

void main() {
    vec4 position = lighting.model * vec4(inPosition, 1.0);
    gl_Position = lighting.viewProjection * position;
    worldPosition = position.xyz;
    // The model matrix only rotates the object, so it also rotates its normals.
    worldNormal = mat3(lighting.model) * inNormal;
}
