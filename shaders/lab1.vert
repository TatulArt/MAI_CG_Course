#version 450

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inColor;

layout(push_constant) uniform PushConstants {
    mat4 mvp;
    vec3 tintColor;
    uint isWireframe;
} pc;

layout(location = 0) out vec3 fragColor;

void main() {
    gl_Position = pc.mvp * vec4(inPosition, 1.0);
    if (pc.isWireframe != 0u) {
        fragColor = vec3(0.08, 0.08, 0.10) * pc.tintColor;
    } else {
        fragColor = inColor * pc.tintColor;
    }
}
