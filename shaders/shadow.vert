#version 450

layout(location = 0) in vec3 inPosition;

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

void main() {
    vec4 position = sampling.isFloor != 0u ? vec4(inPosition, 1.0) : lighting.model * vec4(inPosition, 1.0);
    gl_Position = lighting.lightViewProjection * position;
}
