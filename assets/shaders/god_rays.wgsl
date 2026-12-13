#import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput

@group(0) @binding(0) var screen_texture: texture_2d<f32>;
@group(0) @binding(1) var screen_sampler: sampler;

struct GodRaysSettings {
    sun_uv: vec2<f32>,
    intensity: f32,
    _padding: f32,
}

@group(0) @binding(2) var<uniform> settings: GodRaysSettings;

@fragment
fn fragment(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let base = textureSampleLevel(screen_texture, screen_sampler, in.uv, 0.0);
    if settings.intensity <= 0.0001 {
        return base;
    }

    const SAMPLE_COUNT: i32 = 32;
    let step_uv = (in.uv - settings.sun_uv) / f32(SAMPLE_COUNT);
    var sample_uv = in.uv;
    var rays = vec3<f32>(0.0);
    var decay = 1.0;

    for (var index = 0; index < SAMPLE_COUNT; index = index + 1) {
        sample_uv -= step_uv;
        let sample_color = textureSampleLevel(screen_texture, screen_sampler, sample_uv, 0.0).rgb;
        let luminance = dot(sample_color, vec3<f32>(0.2126, 0.7152, 0.0722));
        let sun_mask = smoothstep(0.58, 0.94, luminance);
        rays += sample_color * sun_mask * decay;
        decay *= 0.96;
    }

    return vec4<f32>(base.rgb + rays * (settings.intensity / f32(SAMPLE_COUNT)), base.a);
}
