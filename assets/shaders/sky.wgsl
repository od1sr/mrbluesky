struct SkyVertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) world_position: vec4<f32>,
    @location(1) world_normal: vec3<f32>,
};

struct SkyMaterial {
    params: vec4<f32>,
};

@group(3) @binding(0) var<uniform> sky: SkyMaterial;
@group(3) @binding(1) var<uniform> cloud: vec4<f32>;          // wind, coverage, detail, density
@group(3) @binding(2) var<uniform> camera_position: vec4<f32>; // world meters
@group(3) @binding(3) var<uniform> lighting: vec4<f32>;        // sun direction, intensity
@group(3) @binding(4) var low_noise: texture_3d<f32>;
@group(3) @binding(5) var low_noise_sampler: sampler;
@group(3) @binding(6) var high_noise: texture_3d<f32>;
@group(3) @binding(7) var high_noise_sampler: sampler;
@group(3) @binding(8) var weather_map: texture_2d<f32>;
@group(3) @binding(9) var weather_sampler: sampler;
@group(3) @binding(10) var<uniform> cloud_optics: vec4<f32>;   // extinction, scattering, g, ambient
@group(3) @binding(11) var<uniform> cloud_sampling: vec4<f32>; // view samples, reserved, multi order, cirrus density
@group(3) @binding(12) var<uniform> atmosphere: vec4<f32>;     // sky intensity, sky g, fog, unused

const PI: f32 = 3.14159265359;
const EARTH_RADIUS_KM: f32 = 6400.0;
const WORLD_VERTICAL_OFFSET_KM: f32 = 0.1;
const ATMOSPHERE_RADIUS_KM: f32 = 6500.0;
const CLOUD_MIN_RADIUS_KM: f32 = 6408.0;
const CLOUD_MAX_RADIUS_KM: f32 = 6476.0;
const CIRRUS_BASE_RADIUS_KM: f32 = 6465.0;
const CIRRUS_TOP_RADIUS_KM: f32 = 6469.0;
const CLOUD_BASE_HEIGHT_KM: f32 = 15.0;
const CLOUD_REFERENCE_DEPTH_KM: f32 = 20.0;
const SKY_VIEW_STEPS: i32 = 16;
const SKY_SUN_STEPS: i32 = 2;
const CLOUD_MAX_VIEW_STEPS: i32 = 512;
const CLOUD_SHADOW_STEPS: i32 = 4;

fn remap(value: f32, min_value: f32, max_value: f32, new_min: f32, new_max: f32) -> f32 {
    let span = max_value - min_value;
    if abs(span) < 0.00001 {
        return new_min;
    }
    return new_min + ((value - min_value) / span) * (new_max - new_min);
}

fn ray_sphere_far(origin: vec3<f32>, direction: vec3<f32>, radius: f32) -> f32 {
    let b = dot(origin, direction);
    let c = dot(origin, origin) - radius * radius;
    let discriminant = b * b - c;
    if discriminant < 0.0 {
        return -1.0;
    }
    return (-b + sqrt(discriminant));
}

fn ray_sphere_near(origin: vec3<f32>, direction: vec3<f32>, radius: f32) -> f32 {
    let b = dot(origin, direction);
    let c = dot(origin, origin) - radius * radius;
    let discriminant = b * b - c;
    if discriminant < 0.0 {
        return -1.0;
    }
    return (-b - sqrt(discriminant));
}

fn cirrus_density(position_km: vec3<f32>, time: f32, footprint_km: f32) -> f32 {
    let height = (length(position_km) - CIRRUS_BASE_RADIUS_KM)
        / (CIRRUS_TOP_RADIUS_KM - CIRRUS_BASE_RADIUS_KM);
    if height <= 0.0 || height >= 1.0 {
        return 0.0;
    }

    let wind_offset = vec3<f32>(time * cloud.x * 0.12, 0.0, time * cloud.x * 0.08);
    let advected = position_km + wind_offset;
    // Sample a slowly varying orientation and two incommensurate noise scales.
    // This is much cheaper than the previous multi-octave sine hash.
    let orientation_noise = textureSampleLevel(
        high_noise,
        high_noise_sampler,
        advected / vec3<f32>(110.0, 24.0, 75.0),
        3.0,
    ).r;
    let orientation_jitter = textureSampleLevel(
        low_noise,
        low_noise_sampler,
        advected / vec3<f32>(190.0, 36.0, 130.0) + vec3<f32>(0.37, 0.11, 0.63),
        2.0,
    ).g;
    let orientation = mix(orientation_noise, orientation_jitter, 0.5);
    let angle = (orientation - 0.5) * 3.14159265;
    let direction = vec2<f32>(cos(angle), sin(angle));
    let across = vec2<f32>(-direction.y, direction.x);
    var broad = vec2<f32>(dot(advected.xz, direction), dot(advected.xz, across))
        / vec2<f32>(240.0, 45.0);
    let placement_warp = textureSampleLevel(
        high_noise,
        high_noise_sampler,
        advected / vec3<f32>(43.0, 17.0, 31.0) + vec3<f32>(0.23, 0.71, 0.41),
        2.0,
    ).rg - vec2<f32>(0.5);
    broad += placement_warp * 1.8;
    let large_noise = textureSampleLevel(
        low_noise,
        low_noise_sampler,
        vec3<f32>(broad.x, height * 0.03, broad.y),
        clamp(log2(max(footprint_km / 0.8, 1.0)), 0.0, 7.0),
    ).r;
    let detail_noise = textureSampleLevel(
        high_noise,
        high_noise_sampler,
        vec3<f32>(broad.x * 2.7 + 0.37, height * 0.08, broad.y * 2.3 + 0.61),
        clamp(log2(max(footprint_km / 0.4, 1.0)), 0.0, 5.0),
    ).g;
    let noise = large_noise * 0.78 + detail_noise * 0.22;
    let footprint_softening = clamp(footprint_km / 8.0, 0.0, 0.07);
    // Threshold noise peaks rather than isolines: this keeps wisps broken
    // into sparse elongated patches instead of continuous parallel streaks.
    let wisps = smoothstep(0.78 - footprint_softening, 0.92 + footprint_softening, noise);
    let vertical_profile = smoothstep(0.0, 0.10, height)
        * (1.0 - smoothstep(0.38, 0.52, height));
    return wisps * vertical_profile * 0.0007 * clamp(cloud_sampling.w, 0.0, 100.0);
}

fn cloud_density(position_km: vec3<f32>, time: f32, footprint_km: f32) -> f32 {
    let cirrus = cirrus_density(position_km, time, footprint_km);
    if cloud.y <= 0.001 {
        return cirrus;
    }
    let wind_offset = vec3<f32>(time * cloud.x, 0.0, time * cloud.x);
    let advected = position_km + wind_offset;
    // Align the downloaded weather map's populated cloud-height region with
    // the initial camera area; the old offset sampled a near-zero height field.
    let weather_uv = fract(advected.xz / 4096.0 + vec2<f32>(0.2, 0.21));
    let weather = textureSampleLevel(
        weather_map,
        weather_sampler,
        weather_uv,
        0.0,
    );

    let size_scale = max(sky.params.y / 19.0, 0.1);
    let noise_position = advected;
    // The low volume is 128^3 and repeats every 48 km; the detail volume is
    // 32^3 and repeats every 4.8 km. Choose each mip from the pixel footprint.
    let low_noise_lod = clamp(log2(max(footprint_km / (0.75 * size_scale), 1.0)) + 0.5, 0.0, 7.0);
    let high_noise_lod = clamp(log2(max(footprint_km / (0.15 * size_scale), 1.0)) + 0.5, 0.0, 5.0);
    let low = textureSampleLevel(
        low_noise,
        low_noise_sampler,
        noise_position / (48.0 * size_scale),
        low_noise_lod,
    );

    // Let weather regions lift and deepen the layer, then break up its lower
    // edge with low-frequency 3D noise so the cloud field does not read as a
    // single spherical sheet.
    // Keep altitude changes tied to the broad weather height field. Using the
    // high-frequency coverage and density channels here created pointed peaks.
    let base_variation = (weather.b - 0.65) * 4.0;
    let local_base = EARTH_RADIUS_KM + CLOUD_BASE_HEIGHT_KM + base_variation;
    let local_depth = 26.0 + weather.b * 20.0;
    var height = (length(position_km) - local_base) / local_depth;
    if height < -0.15 || height > 1.0 {
        return cirrus;
    }
    // Keep cloud bases relatively level and put most of the 3D deformation
    // into the upper half, where it builds rounded tops without hanging lobes.
    height += (low.a - 0.5) * 0.24 * smoothstep(0.30, 0.60, height);
    if height <= 0.0 || height >= 1.0 {
        return cirrus;
    }

    let shape_bottom = (clamp(remap(height, 0.0, 0.07, 0.0, 1.0), 0.0, 1.0));
    let shape_top = (1.0 - smoothstep(weather.b * 0.2, weather.b, height));
    let shape_profile = shape_bottom * shape_top;
    let density_bottom = height * clamp(remap(height, 0.0, 0.15, 0.0, 1.0), 0.0, 1.0);
    let density_top = height * clamp(remap(height, 0.9, 1.0, 1.0, 0.0), 0.0, 1.0);
    let density_profile = density_bottom * density_top * weather.a * 2.0 * cloud.w;

    let high = textureSampleLevel(
        high_noise,
        high_noise_sampler,
        noise_position / (4.8 * size_scale),
        high_noise_lod,
    );
    
    // R in the low-frequency volume is already Perlin-Worley; R in the
    // high-frequency volume is the Worley detail, matching the article's SNsample.
    let high_frequency_weight = clamp(cloud.z, 0.0, 0.99);
    let noise_sample = low.r * (1.0 - high_frequency_weight) + high.r * high_frequency_weight;

    let weather_coverage = max(weather.r, clamp(cloud.y - 0.5, 0.0, 1.0) * weather.g * 2.0);
    let threshold = clamp(
        1.0 - cloud.y * weather_coverage + (sky.params.z - 0.53) * 0.08,
        0.02,
        0.98,
    );
    let raw_density = clamp(remap(noise_sample * shape_profile, threshold, 1.0, 0.0, 1.0), 0.0, 1.0);
    // Blend a broad smooth edge into the coverage mask to keep extreme slider
    // values from producing binary, aliased cloud boundaries.
    let cloud_body = mix(raw_density, smoothstep(0.0, 1.0, raw_density), clamp(sky.params.w, 0.0, 1.0));
    return cloud_body * density_profile + cirrus;
}

fn cloud_direct_density(
    position_km: vec3<f32>,
    sun_direction: vec3<f32>,
    time: f32,
    footprint_km: f32,
) -> f32 {
    let average_step = CLOUD_REFERENCE_DEPTH_KM * 0.01;
    var sum_density = 0.0;
    var sample_position = position_km;

    for (var index = 0; index < CLOUD_SHADOW_STEPS; index = index + 1) {
        var step_length = average_step;
        if index == CLOUD_SHADOW_STEPS - 1 {
            step_length *= 6.0;
        }
        sample_position += sun_direction * step_length;
        sum_density += cloud_density(sample_position, time, footprint_km) * step_length;
    }
    return sum_density;
}

fn phase_hg(mu: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denominator = max(1.0 + g2 - 2.0 * g * mu, 0.0001);
    return (1.0 - g2) / (4.0 * PI * denominator * sqrt(denominator));
}

fn sunlight_tint(sun_direction: vec3<f32>) -> vec3<f32> {
    let sunset = 1.0 - smoothstep(0.03, 0.35, sun_direction.y);
    return mix(vec3<f32>(1.0, 0.96, 0.88), vec3<f32>(1.0, 0.32, 0.08), sunset);
}

fn sunlight_visibility(sun_direction: vec3<f32>) -> f32 {
    // Fade direct illumination through twilight, then let the atmosphere provide
    // only the remaining indirect light once the sun is below the horizon.
    return smoothstep(-0.08, 0.06, sun_direction.y);
}

fn atmosphere_color(origin: vec3<f32>, direction: vec3<f32>, sun_direction: vec3<f32>) -> vec3<f32> {
    let atmosphere_exit = ray_sphere_far(origin, direction, ATMOSPHERE_RADIUS_KM);
    if atmosphere_exit <= 0.0 {
        return vec3<f32>(0.0);
    }

    let ground_hit = ray_sphere_near(origin, direction, EARTH_RADIUS_KM);
    var ray_length = atmosphere_exit;
    if ground_hit > 0.01 {
        ray_length = min(ray_length, ground_hit);
    }

    let view_step = ray_length / f32(SKY_VIEW_STEPS);
    let mu = clamp(dot(direction, sun_direction), -1.0, 1.0);
    let rayleigh_phase = 3.0 / (16.0 * PI) * (1.0 + mu * mu);
    let mie_phase = phase_hg(mu, atmosphere.y);

    let beta_rayleigh = vec3<f32>(0.0058, 0.0135, 0.0331);
    let beta_mie_scattering = vec3<f32>(0.0020, 0.0020, 0.0020);
    let beta_mie_extinction = vec3<f32>(0.0022, 0.0022, 0.0022);
    // PDF values are per metre; the ray marcher integrates kilometres.
    let beta_ozone_extinction = vec3<f32>(0.0020556, 0.0049788, 0.0002136);
    var optical_rayleigh = 0.0;
    var optical_mie = 0.0;
    var optical_ozone = 0.0;
    var accumulated = vec3<f32>(0.0);

    for (var index = 0; index < SKY_VIEW_STEPS; index = index + 1) {
        let distance = (f32(index) + 0.5) * view_step;
        let sample_position = origin + direction * distance;
        let altitude = max(length(sample_position) - EARTH_RADIUS_KM, 0.0);
        let density_rayleigh = exp(-altitude / 8.0);
        let density_mie = exp(-altitude / 1.2);
        let density_ozone = max(0.0, 1.0 - abs(altitude - 25.0) / 15.0);

        let sun_exit = ray_sphere_far(sample_position, sun_direction, ATMOSPHERE_RADIUS_KM);
        let sun_step = max(sun_exit, 0.0) / f32(SKY_SUN_STEPS);
        var sun_rayleigh = 0.0;
        var sun_mie = 0.0;
        var sun_ozone = 0.0;
        for (var light_index = 0; light_index < SKY_SUN_STEPS; light_index = light_index + 1) {
            let light_position = sample_position + sun_direction * ((f32(light_index) + 0.5) * sun_step);
            let light_altitude = max(length(light_position) - EARTH_RADIUS_KM, 0.0);
            sun_rayleigh += exp(-light_altitude / 8.0) * sun_step;
            sun_mie += exp(-light_altitude / 1.2) * sun_step;
            sun_ozone += max(0.0, 1.0 - abs(light_altitude - 25.0) / 15.0) * sun_step;
        }

        let sun_ground_hit = ray_sphere_near(sample_position, sun_direction, EARTH_RADIUS_KM);
        var sun_transmittance = vec3<f32>(0.0);
        if sun_ground_hit <= 0.01 {
            // Apply the three atmospheric filters in the order used by V2.
            sun_transmittance = exp(-beta_rayleigh * sun_rayleigh);
            sun_transmittance *= exp(-beta_mie_extinction * sun_mie);
            sun_transmittance *= exp(-beta_ozone_extinction * sun_ozone);
        }
        var view_transmittance = exp(-beta_rayleigh * optical_rayleigh);
        view_transmittance *= exp(-beta_mie_extinction * optical_mie);
        view_transmittance *= exp(-beta_ozone_extinction * optical_ozone);
        // Carry the remaining light through Rayleigh, Mie, then ozone, as in
        // the article's V2 correction. Each scatter sees the light left by
        // the preceding process instead of sharing one parallel source term.
        var incident_light = view_transmittance * sun_transmittance * lighting.w;
        let rayleigh_scattering = incident_light * beta_rayleigh * density_rayleigh * rayleigh_phase;
        incident_light *= exp(-beta_rayleigh * density_rayleigh * view_step);
        let mie_scattering = incident_light * beta_mie_scattering * density_mie * mie_phase;
        incident_light *= exp(-beta_mie_extinction * density_mie * view_step);
        incident_light *= exp(-beta_ozone_extinction * density_ozone * view_step);
        accumulated += (rayleigh_scattering + mie_scattering) * view_step;

        optical_rayleigh += density_rayleigh * view_step;
        optical_mie += density_mie * view_step;
        optical_ozone += density_ozone * view_step;
    }
    return accumulated * atmosphere.x;
}

fn cloud_ray(
    origin: vec3<f32>, 
    direction: vec3<f32>, 
    max_distance: f32, 
    pixel: vec2<f32>, 
    angular_footprint: f32, 
    ambient_color: vec3<f32>
) -> vec4<f32> {
    // The terrain is a finite local patch, while the cloud shell is spherical
    // and effectively endless. Do not let the shell show through below the
    // local horizon where the terrain mesh no longer fills the view.
    if direction.y <= 0.0 {
        return vec4<f32>(0.0);
    }

    var entry = ray_sphere_far(origin, direction, CLOUD_MIN_RADIUS_KM);
    if length(origin) >= CLOUD_MIN_RADIUS_KM && length(origin) <= CLOUD_MAX_RADIUS_KM {
        entry = 0.0;
    }
    var exit = min(ray_sphere_far(origin, direction, CLOUD_MAX_RADIUS_KM), max_distance);
    let ground_hit = ray_sphere_near(origin, direction, EARTH_RADIUS_KM);
    if ground_hit > 0.01 {
        exit = min(exit, ground_hit);
    }
    if entry < 0.0 || exit <= entry {
        return vec4<f32>(0.0);
    }

    let path_length = exit - entry;
    let requested_samples = i32(cloud_sampling.x + 0.5);
    if requested_samples <= 0 {
        return vec4<f32>(0.0);
    }
    let distance_samples = i32(ceil(path_length / 2.0));
    let sample_count = clamp(max(requested_samples, distance_samples), 0, CLOUD_MAX_VIEW_STEPS);
    if sample_count == 0 {
        return vec4<f32>(0.0);
    }
    // Keep the article's fine step for ordinary rays while ensuring the
    // selected sample count always covers the complete cloud chord.
    let step_length = path_length / f32(sample_count);
    let jitter = fract(52.9829189 * fract(dot(pixel, vec2<f32>(0.06711056, 0.00583715))));
    var distance = entry + jitter * step_length;
    var transmittance = 1.0;
    var color = vec3<f32>(0.0);
    let time = sky.params.x;
    let sun_direction = normalize(lighting.xyz);
    let sun_tint = sunlight_tint(sun_direction);
    let sun_visibility = sunlight_visibility(sun_direction);
    let mu = max(0.0, dot(direction, sun_direction));
    let g = clamp(cloud_optics.z, 0.0, 0.98);
    let ambient_visibility = mix(0.15, 1.0, smoothstep(-0.12, 0.08, sun_direction.y));
    let cloud_scattering = min(cloud_optics.y, cloud_optics.x);
    let multi_count = clamp(i32(cloud_sampling.z + 0.5), 0, 3);
    var view_optical_depth = 0.0;

    for (var index = 0; index < CLOUD_MAX_VIEW_STEPS; index = index + 1) {
        if index >= sample_count || distance >= exit || transmittance < 0.05 {
            break;
        }
        let position = origin + direction * distance;
        // Estimate the world-space footprint of one pixel at this sample and
        // include the distance travelled between ray-march samples.
        let footprint_km = max(step_length, distance * angular_footprint);
        let density = cloud_density(position, time, footprint_km);
        if density > 0.001 {
            let sun_density = cloud_direct_density(position, sun_direction, time, footprint_km);
            let delta_tau = cloud_optics.x * density * step_length;
            let sample_alpha = 1.0 - exp(-delta_tau);
            var order_extinction = 1.0;
            var order_scattering = 1.0;
            var order_g = g;
            var order_g2 = 0.5;
            for (var order = 0; order < 4; order = order + 1) {
                if order > multi_count {
                    break;
                }
                let sun_transmittance = exp(-order_extinction * cloud_optics.x * sun_density);
                let view_transmittance = exp(-order_extinction * cloud_optics.x * view_optical_depth);
                let phase = phase_hg(mu, order_g) + phase_hg(mu, order_g2);
                let order_light = lighting.w * sun_visibility * cloud_scattering * order_scattering * phase
                    * sun_transmittance * view_transmittance;
                color += sun_tint * order_light * density * step_length;
                if order == 0 {
                    // A restrained forward-scattering lift on low-density
                    // samples creates a sun-facing silver lining at cloud edges.
                    let rim = pow(mu, 32.0) * (1.0 - smoothstep(0.1, 1.0, density));
                    let rim_light = lighting.w * sun_visibility * cloud_scattering
                        * sun_transmittance * view_transmittance * density * step_length;
                    color += mix(sun_tint, vec3<f32>(1.0), 0.4) * rim_light * rim * 0.045;
                }
                order_extinction *= 0.5;
                order_scattering *= 0.5;
                order_g *= 0.5;
                order_g2 *= 0.5;
            }
            let ambient_light = ambient_color * cloud_optics.w * ambient_visibility;
            color += ambient_light * transmittance * sample_alpha;
            transmittance *= exp(-delta_tau);
            view_optical_depth += density * step_length;
        }
        distance += step_length;
    }

    let opacity = 1.0 - transmittance;
    if opacity < 0.001 {
        return vec4<f32>(0.0);
    }
    // Restrict fog to a narrow angular band around the horizon. A linear
    // 1-|y| ramp kept most skyward cloud rays near full fog strength.
    let horizon_weight = 1.0 - smoothstep(0.0, 0.12, abs(direction.y));
    var fog_blend = 1.0 - exp(-horizon_weight * atmosphere.z);
    fog_blend = fog_blend * fog_blend * fog_blend;
    let cloud_color = mix(
        color + ambient_color * cloud_optics.w,
        ambient_color,
        fog_blend,
    );
    return vec4<f32>(cloud_color, 1.0);
}

@fragment
fn fragment(mesh: SkyVertexOutput) -> @location(0) vec4<f32> {
    let ray = normalize(mesh.world_position.xyz - camera_position.xyz);

    // Derivatives are evaluated before entering the divergent ray-march loop;
    // implicit texture derivatives are unreliable inside that loop.
    let angular_footprint = max(length(dpdx(ray)), length(dpdy(ray)));
    let origin = vec3<f32>(
        camera_position.x * 0.001,
        EARTH_RADIUS_KM + (camera_position.y * 0.001 + WORLD_VERTICAL_OFFSET_KM),
        camera_position.z * 0.001,
    );
    let sun_direction = normalize(lighting.xyz);
    let sun_tint = sunlight_tint(sun_direction);
    let sun_visibility = sunlight_visibility(sun_direction);
    let atmospheric_light = atmosphere_color(origin, ray, sun_direction);
    let sun_mu = dot(ray, sun_direction);
    let sun_radius = 0.00465;
    let sun_disk = smoothstep(cos(sun_radius + 0.0007), cos(sun_radius - 0.0007), sun_mu);
    let sun_glow = pow(max(sun_mu, 0.0), 96.0) * 0.25;
    let sun_color = sun_tint * sun_visibility * (sun_disk * lighting.w + sun_glow * lighting.w * 0.2);
    let background = atmospheric_light + sun_color;

    let cloud_distance = length(mesh.world_position.xyz - camera_position.xyz) * 0.001;
    let clouds = cloud_ray(origin, ray, cloud_distance, mesh.position.xy, angular_footprint, background);
    let linear_color = mix(background, clouds.rgb, clouds.a);

    // The Bevy window target is sRGB. Apply the article's simple tone map in linear space.
    let mapped_color = linear_color / (vec3<f32>(1.0) + linear_color);
    return vec4<f32>(mapped_color, 1.0);
}
