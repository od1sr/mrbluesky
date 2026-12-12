struct SkyVertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) world_position: vec4<f32>,
    @location(1) world_normal: vec3<f32>,
};

struct SkyMaterial {
    params: vec4<f32>,
};

@group(3) @binding(0)
var<uniform> sky: SkyMaterial;

@group(3) @binding(1)
var<uniform> cloud: vec4<f32>;

fn hash3(point: vec3<f32>) -> f32 {
    let x = bitcast<u32>(i32(point.x));
    let y = bitcast<u32>(i32(point.y));
    let z = bitcast<u32>(i32(point.z));
    var hash = x * 0x8da6b343u ^ y * 0xd8163841u ^ z * 0xcb1ab31fu;
    hash = hash ^ (hash >> 16u);
    hash = hash * 0x7feb352du;
    hash = hash ^ (hash >> 15u);
    hash = hash * 0x846ca68bu;
    hash = hash ^ (hash >> 16u);
    return f32(hash) / 4294967295.0;
}

fn value_noise(point: vec3<f32>) -> f32 {
    let cell = floor(point);
    let local = fract(point);
    let blend = local * local * (vec3<f32>(3.0) - 2.0 * local);

    let n000 = hash3(cell + vec3<f32>(0.0, 0.0, 0.0));
    let n100 = hash3(cell + vec3<f32>(1.0, 0.0, 0.0));
    let n010 = hash3(cell + vec3<f32>(0.0, 1.0, 0.0));
    let n110 = hash3(cell + vec3<f32>(1.0, 1.0, 0.0));
    let n001 = hash3(cell + vec3<f32>(0.0, 0.0, 1.0));
    let n101 = hash3(cell + vec3<f32>(1.0, 0.0, 1.0));
    let n011 = hash3(cell + vec3<f32>(0.0, 1.0, 1.0));
    let n111 = hash3(cell + vec3<f32>(1.0, 1.0, 1.0));

    let lower = mix(
        mix(n000, n100, blend.x),
        mix(n010, n110, blend.x),
        blend.y,
    );
    let upper = mix(
        mix(n001, n101, blend.x),
        mix(n011, n111, blend.x),
        blend.y,
    );
    return mix(lower, upper, blend.z);
}

fn cloud_fbm(point: vec3<f32>) -> f32 {
    var sample_point = point;
    var amplitude = 0.5;
    var value = 0.0;
    var amplitude_sum = 0.0;

    for (var octave = 0; octave < 3; octave = octave + 1) {
        value += value_noise(sample_point) * amplitude;
        amplitude_sum += amplitude;
        sample_point = sample_point * 2.03 + vec3<f32>(19.1, 7.7, 13.4);
        amplitude *= 0.5;
    }

    return value / amplitude_sum;
}

@fragment
fn fragment(mesh: SkyVertexOutput) -> @location(0) vec4<f32> {
    // The dome supplies only the sky gradient. Clouds are rendered on a separate
    // horizontal world-space sheet, so their scale no longer changes with view angle.
    if cloud.w > 0.5 {
        let time = sky.params.x;
        let frequency = sky.params.y * 0.00035;
        let drift = vec2<f32>(time * cloud.x, -time * cloud.x * 0.564);
        let point = vec3<f32>(mesh.world_position.xz * frequency + drift, 0.37);
        let broad_shape = cloud_fbm(point);
        let fine_detail = value_noise(point * 3.4 + vec3<f32>(5.7, 2.3, 11.8));
        let density = broad_shape + (fine_detail - 0.5) * cloud.z;
        let alpha = smoothstep(sky.params.z, sky.params.z + sky.params.w, density) * cloud.y;

        // A broad light-to-shadow ramp gives the cloud tops and undersides more depth.
        let highlight = smoothstep(sky.params.z + sky.params.w * 0.15, sky.params.z + sky.params.w * 1.6, density);
        let underside = vec3<f32>(0.48, 0.59, 0.72);
        let lit_edge = vec3<f32>(1.0, 0.99, 0.97);
        let color = mix(underside, lit_edge, highlight);
        return vec4<f32>(color, alpha);
    }

    let direction = normalize(mesh.world_position.xyz);
    let horizon = vec3<f32>(0.62, 0.79, 0.97);
    let zenith = vec3<f32>(0.055, 0.25, 0.64);
    let deep_sky = vec3<f32>(0.13, 0.29, 0.52);
    let below_horizon = smoothstep(-0.82, -0.05, direction.y);
    let lower_sky = mix(deep_sky, horizon, below_horizon);
    let upper_sky = mix(horizon, zenith, smoothstep(-0.02, 0.86, direction.y));
    let sky_mix = smoothstep(-0.08, 0.10, direction.y);
    var sky_color = mix(lower_sky, upper_sky, sky_mix);
    let warm_horizon = exp(-abs(direction.y) * 11.0);
    sky_color += vec3<f32>(0.10, 0.075, 0.035) * warm_horizon;
    return vec4<f32>(sky_color, 1.0);
}
