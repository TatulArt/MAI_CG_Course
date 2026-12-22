#version 450

layout(location = 0) in vec3 worldPosition;
layout(location = 1) flat in vec3 worldNormal;
layout(location = 2) in vec2 uv;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0, std140) uniform Lighting {
    mat4 viewProjection;
    mat4 model;
    vec4 cameraPosition;
    vec4 cameraForward; // w is 1 for orthographic projection.
    vec4 ambient; // w is ambient intensity.
    vec4 lightDirection; // xyz points in the direction the light travels.
    vec4 lightColor; // w is directional intensity.
    vec4 specular; // rgb includes the specular strength, w is shininess.
} lighting;

layout(set = 0, binding = 1) uniform sampler2D albedoTexture;

vec3 unitVector(vec3 value) {
    return value * inversesqrt(max(dot(value, value), 1e-12));
}

void main() {
    vec3 albedo = texture(albedoTexture, uv).rgb;
    vec3 normal = normalize(worldNormal);
    vec3 lightDir = -lighting.lightDirection.xyz;
    vec3 viewDir = lighting.cameraForward.w != 0.0
        ? -lighting.cameraForward.xyz
        : unitVector(lighting.cameraPosition.xyz - worldPosition);
    float diffuse = max(dot(normal, lightDir), 0.0);
    float highlight = 0.0;
    if (diffuse > 0.0) {
        vec3 halfDir = unitVector(lightDir + viewDir);
        highlight = pow(max(dot(normal, halfDir), 0.0), lighting.specular.w);
    }

    vec3 ambient = albedo * lighting.ambient.rgb * lighting.ambient.w;
    vec3 radiance = lighting.lightColor.rgb * lighting.lightColor.w;
    vec3 direct = radiance * (albedo * diffuse + lighting.specular.rgb * highlight);
    outColor = vec4(ambient + direct, 1.0);
}
