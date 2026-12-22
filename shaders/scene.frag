#version 450

layout(location = 0) in vec3 worldPosition;
layout(location = 1) flat in vec3 worldNormal;
layout(location = 2) in vec2 uv;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0, std140) uniform Lighting {
    mat4 viewProjection;
    mat4 model;
    mat4 lightViewProjection;
    vec4 cameraPosition;
    vec4 cameraForward; // w is 1 for orthographic projection.
    vec4 ambient; // w is ambient intensity.
    vec4 lightDirection; // xyz points in the direction the light travels.
    vec4 lightColor; // w is directional intensity.
    vec4 specular; // rgb includes the specular strength, w is shininess.
    vec4 shadowParams;
} lighting;

layout(set = 0, binding = 1) uniform sampler2D albedoTexture;
layout(set = 0, binding = 2) uniform sampler2DShadow shadowMap;

layout(push_constant) uniform Sampling {
    float time;
    float strength;
    float scale;
    uint enabled;
    uint isFloor;
} sampling;

vec3 sampleAlbedo() {
    if (sampling.enabled == 0u) {
        return texture(albedoTexture, uv).rgb;
    }

    float time = sampling.time;
    vec2 wave = vec2(sin(uv.y * 12.5663706 + time),
                     cos(uv.x * 12.5663706 - time));
    vec2 firstUV = uv * sampling.scale + 0.06 * sampling.strength * wave
                   + vec2(0.12 * sin(time), 0.08 * cos(time));
    vec2 secondUV = vec2(1.0 - uv.y, uv.x) * sampling.scale
                    + vec2(0.1 * cos(time), 0.12 * sin(time));
    vec3 first = texture(albedoTexture, firstUV).rgb;
    vec3 second = texture(albedoTexture, secondUV).rgb;
    float blend = sampling.strength * (0.25 + 0.25 * sin(time));
    vec3 tint = vec3(0.75) + 0.25 * cos(vec3(0.0, 2.0943951, 4.1887902) + time);
    return mix(first, second, blend) * mix(vec3(1.0), tint, sampling.strength);
}

vec3 unitVector(vec3 value) {
    return value * inversesqrt(max(dot(value, value), 1e-12));
}

float shadowVisibility() {
    vec4 clip = lighting.lightViewProjection * vec4(worldPosition, 1.0);
    vec3 projected = clip.xyz / clip.w;
    vec2 shadowUV = projected.xy * 0.5 + 0.5;
    if (any(lessThan(shadowUV, vec2(0.0))) || any(greaterThan(shadowUV, vec2(1.0))) ||
        projected.z < 0.0 || projected.z > 1.0) {
        return 1.0;
    }
    return texture(shadowMap, vec3(shadowUV, projected.z - lighting.shadowParams.x));
}

void main() {
    vec3 albedo = sampling.isFloor != 0u ? vec3(0.55, 0.55, 0.55) : sampleAlbedo();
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
    outColor = vec4(ambient + shadowVisibility() * direct, 1.0);
}
