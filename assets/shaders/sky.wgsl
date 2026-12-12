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

    let time = sky.params.x;
    let wind_speed = cloud.x;
    let wind = vec3<f32>(time * wind_speed, time * wind_speed * 0.327, -time * wind_speed * 0.564);
    let cloud_point = direction * sky.params.y + wind;
    let large_clouds = cloud_fbm(cloud_point);
    let fine_detail = value_noise(cloud_point * 3.4 + vec3<f32>(5.7, 2.3, 11.8));
    let detailed_clouds = large_clouds + (fine_detail - 0.5) * cloud.z;
    let cloud_band = cloud.y + (1.0 - cloud.y) * smoothstep(-0.55, 0.85, direction.y);
    let cloud_coverage = smoothstep(sky.params.z, sky.params.z + sky.params.w, detailed_clouds) * cloud_band;

    let cloud_highlight = smoothstep(sky.params.z + sky.params.w * 0.22, sky.params.z + sky.params.w * 1.8, detailed_clouds);
    let cloud_shadow = vec3<f32>(0.62, 0.72, 0.82);
    let cloud_sunlit = vec3<f32>(1.0, 0.99, 0.96);
    let cloud_color = mix(cloud_shadow, cloud_sunlit, cloud_highlight);
    let final_color = mix(sky_color, cloud_color, cloud_coverage);

    return vec4<f32>(final_color, 1.0);
}
