use bevy::{
    asset::RenderAssetUsages,
    image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor},
    material::specialize::SpecializedMeshPipelineError,
    mesh::MeshVertexBufferLayoutRef,
    pbr::{MaterialPipeline, MaterialPipelineKey},
    prelude::*,
    reflect::TypePath,
    render::render_resource::{
        AsBindGroup, Extent3d, RenderPipelineDescriptor, TextureDimension, TextureFormat,
    },
    shader::ShaderRef,
    text::FontSize,
    ui_widgets::{
        Slider, SliderOrientation, SliderRange, SliderThumb, SliderValue, TrackClick, ValueChange,
        slider_self_update,
    },
    window::{CursorGrabMode, CursorOptions, PrimaryWindow},
};

const SKY_SHADER: &str = "shaders/sky.wgsl";
// The sky dome is centered on the camera and also bounds the cloud ray march.
const DEFAULT_SKY_RADIUS: f32 = 941_485.0;
const CAMERA_FAR: f32 = 1_400_000.0;
const MOUSE_SENSITIVITY: f32 = 0.0025;

fn sun_direction_from_elevation(elevation_degrees: f32) -> Vec3 {
    let elevation = elevation_degrees.to_radians();
    let horizontal = elevation.cos();
    Vec3::new(0.1576 * horizontal, elevation.sin(), -0.9875 * horizontal).normalize()
}

fn main() {
    App::new()
        .add_plugins((
            DefaultPlugins
                .set(AssetPlugin {
                    watch_for_changes_override: Some(true),
                    ..default()
                })
                .set(WindowPlugin {
                    primary_window: Some(Window {
                        title: "MrBlueSky — procedural sky".into(),
                        resolution: (1440, 900).into(),
                        resizable: true,
                        ..default()
                    }),
                    ..default()
                }),
            MaterialPlugin::<SkyMaterial>::default(),
        ))
        .insert_resource(ClearColor(Color::srgb(0.34, 0.58, 0.86)))
        .init_resource::<CloudSettings>()
        .add_observer(slider_self_update)
        .add_observer(apply_cloud_slider)
        .add_systems(Startup, setup)
        .add_systems(
            Update,
            (
                control_camera,
                toggle_weather_map_preview,
                animate_clouds,
                update_fps_counter,
                update_slider_thumbs,
                update_cloud_labels,
            )
                .chain(),
        )
        .run();
}

#[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
struct SkyMaterial {
    #[uniform(0)]
    params: Vec4,
    #[uniform(1)]
    cloud_params: Vec4,
    #[uniform(2)]
    camera_position: Vec4,
    #[uniform(3)]
    lighting: Vec4,
    #[texture(4, dimension = "3d")]
    #[sampler(5)]
    noise_volume: Handle<Image>,
    #[texture(6, dimension = "3d")]
    #[sampler(7)]
    high_noise_volume: Handle<Image>,
    #[texture(8, dimension = "2d")]
    #[sampler(9)]
    weather_map: Handle<Image>,
    #[uniform(10)]
    cloud_optics: Vec4,
    #[uniform(11)]
    cloud_sampling: Vec4,
    #[uniform(12)]
    atmosphere: Vec4,
}

#[derive(Resource)]
struct CloudSettings {
    scale: f32,
    threshold: f32,
    edge: f32,
    wind: f32,
    coverage: f32,
    detail: f32,
    sky_radius: f32,
    cloud_density: f32,
    sun_height: f32,
    sun_intensity: f32,
    sky_intensity: f32,
    extinction: f32,
    scattering: f32,
    phase_g: f32,
    ambient: f32,
    fog: f32,
    multi_samples: f32,
}

impl Default for CloudSettings {
    fn default() -> Self {
        Self {
            scale: 21.42,
            threshold: 0.40,
            edge: 0.80,
            wind: 0.75,
            coverage: 0.90,
            detail: 0.24,
            sky_radius: DEFAULT_SKY_RADIUS,
            cloud_density: 8.71,
            sun_height: -3.08,
            sun_intensity: 20.67,
            sky_intensity: 2.33,
            extinction: 7.04,
            scattering: 4.19,
            phase_g: 0.92,
            ambient: 1.0,
            fog: 7.85,
            multi_samples: 4.22,
        }
    }
}

#[derive(Component, Clone, Copy)]
enum CloudControl {
    Scale,
    Threshold,
    Edge,
    Wind,
    Coverage,
    Detail,
    SkyRadius,
    Density,
    SunHeight,
    SunIntensity,
    SkyIntensity,
    Extinction,
    Scattering,
    PhaseG,
    Ambient,
    Fog,
    MultiSamples,
}

#[derive(Component)]
struct CloudValueLabel(CloudControl);

fn apply_cloud_slider(
    change: On<ValueChange<f32>>,
    controls: Query<&CloudControl>,
    mut settings: ResMut<CloudSettings>,
) {
    let Ok(control) = controls.get(change.source) else {
        return;
    };
    match control {
        CloudControl::Scale => settings.scale = change.value,
        CloudControl::Threshold => settings.threshold = change.value,
        CloudControl::Edge => settings.edge = change.value,
        CloudControl::Wind => settings.wind = change.value,
        CloudControl::Coverage => settings.coverage = change.value,
        CloudControl::Detail => settings.detail = change.value,
        CloudControl::SkyRadius => settings.sky_radius = change.value,
        CloudControl::Density => settings.cloud_density = change.value,
        CloudControl::SunHeight => settings.sun_height = change.value,
        CloudControl::SunIntensity => settings.sun_intensity = change.value,
        CloudControl::SkyIntensity => settings.sky_intensity = change.value,
        CloudControl::Extinction => settings.extinction = change.value,
        CloudControl::Scattering => settings.scattering = change.value,
        CloudControl::PhaseG => settings.phase_g = change.value,
        CloudControl::Ambient => settings.ambient = change.value,
        CloudControl::Fog => settings.fog = change.value,
        CloudControl::MultiSamples => settings.multi_samples = change.value,
    }
}

impl Material for SkyMaterial {
    fn fragment_shader() -> ShaderRef {
        SKY_SHADER.into()
    }

    fn specialize(
        _pipeline: &MaterialPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        _layout: &MeshVertexBufferLayoutRef,
        _key: MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        // The camera is inside the sphere, so the inner faces must be visible.
        descriptor.primitive.cull_mode = None;
        Ok(())
    }
}

#[derive(Component)]
struct SkyCamera {
    yaw: f32,
    pitch: f32,
}

#[derive(Component)]
struct FpsCounter;

const CLOUD_NOISE_SIZE: u32 = 128;
const HIGH_NOISE_SIZE: u32 = 32;
const WEATHER_MAP_SIZE: u32 = 256;

fn noise_hash(x: i32, y: i32, z: i32, period: i32, seed: u32) -> f32 {
    let wrap = |value: i32| value.rem_euclid(period) as u32;
    let mut hash = wrap(x).wrapping_mul(0x8da6_b343)
        ^ wrap(y).wrapping_mul(0xd816_3841)
        ^ wrap(z).wrapping_mul(0xcb1a_b31f)
        ^ seed;
    hash ^= hash >> 16;
    hash = hash.wrapping_mul(0x7feb_352d);
    hash ^= hash >> 15;
    hash = hash.wrapping_mul(0x846c_a68b);
    hash ^= hash >> 16;
    (hash >> 8) as f32 / 16_777_215.0
}

fn periodic_value_noise_seed(point: Vec3, period: i32, seed: u32) -> f32 {
    let cell = point.floor().as_ivec3();
    let local = point.fract();
    let blend = local * local * (Vec3::splat(3.0) - 2.0 * local);
    let sample = |x, y, z| noise_hash(cell.x + x, cell.y + y, cell.z + z, period, seed);
    let x00 = sample(0, 0, 0) * (1.0 - blend.x) + sample(1, 0, 0) * blend.x;
    let x10 = sample(0, 1, 0) * (1.0 - blend.x) + sample(1, 1, 0) * blend.x;
    let x01 = sample(0, 0, 1) * (1.0 - blend.x) + sample(1, 0, 1) * blend.x;
    let x11 = sample(0, 1, 1) * (1.0 - blend.x) + sample(1, 1, 1) * blend.x;
    let lower = x00 * (1.0 - blend.y) + x10 * blend.y;
    let upper = x01 * (1.0 - blend.y) + x11 * blend.y;
    lower * (1.0 - blend.z) + upper * blend.z
}

fn periodic_value_noise(point: Vec3, period: i32) -> f32 {
    periodic_value_noise_seed(point, period, 0x1234_5678)
}

fn smoothstep_range(value: f32, edge0: f32, edge1: f32) -> f32 {
    let t = ((value - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn periodic_worley_noise(point: Vec3, period: i32) -> f32 {
    let cell = point.floor().as_ivec3();
    let local = point.fract();
    let mut nearest_squared = 4.0_f32;

    for z in -1..=1 {
        for y in -1..=1 {
            for x in -1..=1 {
                let cx = cell.x + x;
                let cy = cell.y + y;
                let cz = cell.z + z;
                let feature = Vec3::new(
                    noise_hash(cx, cy, cz, period, 0xa53c_9e13),
                    noise_hash(cx, cy, cz, period, 0x65d2_0f4b),
                    noise_hash(cx, cy, cz, period, 0xc2b2_ae35),
                );
                let delta = Vec3::new(x as f32, y as f32, z as f32) + feature - local;
                nearest_squared = nearest_squared.min(delta.length_squared());
            }
        }
    }

    (1.0 - nearest_squared.sqrt() / 1.5).clamp(0.0, 1.0)
}

fn periodic_worley_distance_2d(point: Vec2, period: i32, seed: u32) -> f32 {
    let cell = point.floor().as_ivec2();
    let local = point.fract();
    let mut nearest_squared = 4.0_f32;

    for y in -1..=1 {
        for x in -1..=1 {
            let cx = cell.x + x;
            let cy = cell.y + y;
            let feature = Vec2::new(
                noise_hash(cx, cy, 0, period, seed),
                noise_hash(cx, cy, 0, period, seed ^ 0x9e37_79b9),
            );
            let delta = Vec2::new(x as f32, y as f32) + feature - local;
            nearest_squared = nearest_squared.min(delta.length_squared());
        }
    }

    nearest_squared.sqrt()
}

fn generate_cloud_noise_volume() -> Image {
    let size = CLOUD_NOISE_SIZE as usize;
    let mut data = Vec::with_capacity(size * size * size * 4);

    for z in 0..size {
        for y in 0..size {
            for x in 0..size {
                let uvw = Vec3::new(x as f32, y as f32, z as f32) / CLOUD_NOISE_SIZE as f32;
                let perlin = periodic_value_noise(uvw * 4.0, 4) * 0.625
                    + periodic_value_noise(uvw * 8.0, 8) * 0.25
                    + periodic_value_noise(uvw * 16.0, 16) * 0.125;
                let worley_high = periodic_worley_noise(uvw * 16.0, 16);
                let worley_mid = periodic_worley_noise(uvw * 8.0, 8);
                let worley_low = periodic_worley_noise(uvw * 4.0, 4);
                let worley_fbm = worley_high * 0.625 + worley_mid * 0.25 + worley_low * 0.125;
                let perlin_worley = ((perlin - worley_fbm + 1.0) / (2.0 - worley_fbm))
                    .clamp(0.0, 1.0);
                data.extend([
                    (perlin_worley * 255.0) as u8,
                    (worley_high * 255.0) as u8,
                    (worley_mid * 255.0) as u8,
                    (worley_low * 255.0) as u8,
                ]);
            }
        }
    }

    make_tiled_noise_image(data, CLOUD_NOISE_SIZE, CLOUD_NOISE_SIZE, CLOUD_NOISE_SIZE, TextureDimension::D3)
}

fn generate_high_noise_volume() -> Image {
    let size = HIGH_NOISE_SIZE as usize;
    let mut data = Vec::with_capacity(size * size * size * 4);
    for z in 0..size {
        for y in 0..size {
            for x in 0..size {
                let uvw = Vec3::new(x as f32, y as f32, z as f32) / HIGH_NOISE_SIZE as f32;
                let worley_high = periodic_worley_noise(uvw * 16.0, 16);
                let worley_mid = periodic_worley_noise(uvw * 8.0, 8);
                let worley_low = periodic_worley_noise(uvw * 4.0, 4);
                let worley_fbm = worley_high * 0.625 + worley_mid * 0.25 + worley_low * 0.125;
                data.extend([
                    (worley_fbm * 255.0) as u8,
                    (periodic_worley_noise(uvw * 8.0, 8) * 255.0) as u8,
                    (periodic_worley_noise(uvw * 4.0, 4) * 255.0) as u8,
                    0,
                ]);
            }
        }
    }
    make_tiled_noise_image(data, HIGH_NOISE_SIZE, HIGH_NOISE_SIZE, HIGH_NOISE_SIZE, TextureDimension::D3)
}

fn generate_weather_map() -> Image {
    let size = WEATHER_MAP_SIZE as usize;
    let mut data = Vec::with_capacity(size * size * 4);
    for y in 0..size {
        for x in 0..size {
            let uv = Vec3::new(x as f32, y as f32, 0.0) / WEATHER_MAP_SIZE as f32;
            let warp_x = periodic_value_noise_seed(uv * 3.0, 3, 0x81a2_8c31) - 0.5;
            let warp_y = periodic_value_noise_seed(
                uv * 3.0 + Vec3::new(11.0, 29.0, 0.0),
                3,
                0x3f84_d5b5,
            ) - 0.5;
            let warped_uv = uv + Vec3::new(warp_x * 0.16, warp_y * 0.16, 0.0);
            let high_uv = warped_uv + Vec3::new(17.0, 41.0, 0.0);
            let warped_map_uv = Vec2::new(warped_uv.x, warped_uv.y);
            // Use more, smaller weather formations across the same world-sized
            // map so the sky contains several cloud banks instead of a few vast sheets.
            let low_distance = periodic_worley_distance_2d(warped_map_uv * 48.0, 48, 0x2c1b_3c6d);
            let high_distance = periodic_worley_distance_2d(warped_map_uv * 72.0, 72, 0xbb67_ae85);
            let low_coverage = 1.0 - smoothstep_range(low_distance, 0.22, 0.52);
            let high_coverage = 1.0 - smoothstep_range(high_distance, 0.18, 0.44);
            // Broad low-frequency field drives both local cloud base and top,
            // giving cloud clusters different vertical profiles.
            let height = 0.35
                + periodic_value_noise_seed(warped_uv * 12.0, 12, 0x9b05_688c) * 0.60;
            let density = 0.65
                + periodic_value_noise_seed(high_uv * 48.0, 48, 0x1f83_d9ab) * 0.35;
            data.extend([
                (low_coverage * 255.0) as u8,
                (high_coverage * 255.0) as u8,
                (height * 255.0) as u8,
                (density * 255.0) as u8,
            ]);
        }
    }
    make_tiled_noise_image(data, WEATHER_MAP_SIZE, WEATHER_MAP_SIZE, 1, TextureDimension::D2)
}

fn make_tiled_noise_image(
    data: Vec<u8>,
    width: u32,
    height: u32,
    depth: u32,
    dimension: TextureDimension,
) -> Image {
    let mut mip_data = data.clone();
    let mip_level_count = append_box_filtered_mips(
        &mut mip_data,
        width,
        height,
        depth,
        dimension,
    );
    let mut image = Image::new(
        Extent3d {
            width,
            height,
            depth_or_array_layers: depth,
        },
        dimension,
        data,
        TextureFormat::Rgba8Unorm,
        RenderAssetUsages::default(),
    );
    image.data = Some(mip_data);
    image.texture_descriptor.mip_level_count = mip_level_count;
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::Repeat,
        address_mode_v: ImageAddressMode::Repeat,
        address_mode_w: ImageAddressMode::Repeat,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Linear,
        ..default()
    });
    image
}

fn append_box_filtered_mips(
    all_mips: &mut Vec<u8>,
    width: u32,
    height: u32,
    depth: u32,
    dimension: TextureDimension,
) -> u32 {
    let is_3d = dimension == TextureDimension::D3;
    let mut previous = all_mips.clone();
    let (mut previous_width, mut previous_height, mut previous_depth) = (width, height, depth);
    let mut mip_level_count = 1;

    while previous_width > 1 || previous_height > 1 || (is_3d && previous_depth > 1) {
        let next_width = (previous_width / 2).max(1);
        let next_height = (previous_height / 2).max(1);
        let next_depth = if is_3d { (previous_depth / 2).max(1) } else { 1 };
        let mut next = Vec::with_capacity((next_width * next_height * next_depth * 4) as usize);
        let z_samples = if is_3d { 2 } else { 1 };

        for z in 0..next_depth {
            for y in 0..next_height {
                for x in 0..next_width {
                    let mut channels = [0_u32; 4];
                    let mut sample_count = 0_u32;
                    for dz in 0..z_samples {
                        for dy in 0..2 {
                            for dx in 0..2 {
                                let source_x = (x * 2 + dx).min(previous_width - 1);
                                let source_y = (y * 2 + dy).min(previous_height - 1);
                                let source_z = (z * 2 + dz).min(previous_depth - 1);
                                let source_index = (((source_z * previous_height + source_y)
                                    * previous_width
                                    + source_x)
                                    * 4) as usize;
                                for channel in 0..4 {
                                    channels[channel] += previous[source_index + channel] as u32;
                                }
                                sample_count += 1;
                            }
                        }
                    }
                    next.extend(channels.map(|sum| (sum / sample_count) as u8));
                }
            }
        }

        all_mips.extend_from_slice(&next);
        previous = next;
        previous_width = next_width;
        previous_height = next_height;
        previous_depth = next_depth;
        mip_level_count += 1;
    }

    mip_level_count
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<SkyMaterial>>,
    mut images: ResMut<Assets<Image>>,
    asset_server: Res<AssetServer>,
) {
    let noise_volume = images.add(generate_cloud_noise_volume());
    let high_noise_volume = images.add(generate_high_noise_volume());
    let weather_map_image = generate_weather_map();
    let mut weather_preview = weather_map_image.clone();
    if let Some(pixels) = weather_preview.data.as_mut() {
        for pixel in pixels.chunks_exact_mut(4) {
            pixel[3] = 255;
        }
    }
    let weather_map = images.add(weather_map_image);
    let weather_map_preview = images.add(weather_preview);
    let sky_material = materials.add(SkyMaterial {
        params: Vec4::new(0.0, 21.42, 0.40, 0.80),
        cloud_params: Vec4::new(0.75, 0.90, 0.24, 8.71),
        camera_position: Vec4::ZERO,
        lighting: sun_direction_from_elevation(-3.08).extend(20.67),
        noise_volume,
        high_noise_volume,
        weather_map: weather_map.clone(),
        cloud_optics: Vec4::new(7.04, 4.19, 0.92, 0.85),
        cloud_sampling: Vec4::new(0.0, 0.0, 4.22, 0.0),
        atmosphere: Vec4::new(2.33, 0.95, 7.85, 0.0),
    });

    commands.spawn((
        Name::new("Weather map preview (F3)"),
        Node {
            position_type: PositionType::Absolute,
            left: px(20),
            bottom: px(20),
            width: px(256),
            height: px(256),
            ..default()
        },
        ImageNode::new(weather_map_preview),
        Visibility::Hidden,
        WeatherMapPreview,
    ));

    commands.spawn((
        Name::new("Procedural sky and volumetric clouds"),
        Mesh3d(meshes.add(Sphere::new(1.0).mesh().uv(128, 64))),
        MeshMaterial3d(sky_material),
        SkyDome,
        Transform::from_scale(Vec3::splat(DEFAULT_SKY_RADIUS)),
    ));

    let sun_direction = sun_direction_from_elevation(-3.08);
    commands.spawn((
        Name::new("Sun light"),
        DirectionalLight {
            illuminance: 12_000.0,
            shadow_maps_enabled: false,
            ..default()
        },
        SunLight,
        Transform::from_rotation(Quat::from_rotation_arc(Vec3::NEG_Z, -sun_direction)),
    ));

    commands.spawn((
        Name::new("Sky camera"),
        Camera3d::default(),
        Projection::Perspective(PerspectiveProjection {
            far: CAMERA_FAR,
            ..default()
        }),
        Transform::default(),
        SkyCamera {
            yaw: 0.0,
            pitch: 0.0,
        },
    ));

    commands.spawn((
        Name::new("Controls"),
        Text::new("FPS: 0"),
        FpsCounter,
        TextFont {
            font_size: FontSize::Px(17.0),
            ..default()
        },
        TextColor(Color::srgba(0.94, 0.27, 0.2, 0.94)),
        Node {
            position_type: PositionType::Absolute,
            top: px(22),
            left: px(24),
            ..default()
        },
    ));

    commands.spawn((
        WorldAssetRoot(asset_server.load(GltfAssetLabel::Scene(0).from_asset("models/hills.glb"))),
        Transform::from_xyz(0.0, -15.0, 0.0),
    ));

    let panel = commands
        .spawn((
            Node {
                position_type: PositionType::Absolute,
                right: px(20),
                top: px(20),
                width: px(310),
                max_height: percent(90),
                padding: UiRect::all(px(14)),
                flex_direction: FlexDirection::Column,
                row_gap: px(8),
                overflow: Overflow::scroll_y(),
                ..default()
            },
            BackgroundColor(Color::srgba(0.025, 0.06, 0.12, 0.82)),
        ))
        .id();
    commands.entity(panel).with_children(|parent| {
        parent.spawn((
            Text::new("CLOUD SETTINGS"),
            TextFont {
                font_size: FontSize::Px(16.0),
                ..default()
            },
            TextColor(Color::WHITE),
        ));
        spawn_cloud_slider(parent, "CLOUD SCALE", CloudControl::Scale, 21.42, 10.0, 32.0);
        spawn_cloud_slider(parent, "COVERAGE", CloudControl::Coverage, 0.90, 0.0, 1.0);
        spawn_cloud_slider(
            parent,
            "EDGE SOFTNESS",
            CloudControl::Edge,
            0.80,
            0.0,
            1.0,
        );
        spawn_cloud_slider(parent, "WIND SPEED", CloudControl::Wind, 0.75, 0.0, 1.0);
        spawn_cloud_slider(parent, "DETAIL", CloudControl::Detail, 0.24, 0.0, 0.24);
        spawn_cloud_slider(
            parent,
            "CLOUD DISTANCE",
            CloudControl::SkyRadius,
            DEFAULT_SKY_RADIUS,
            300_000.0,
            1_300_000.0,
        );
        spawn_cloud_slider(
            parent,
            "CLOUD THRESHOLD",
            CloudControl::Threshold,
            0.40,
            0.0,
            1.0,
        );
        spawn_cloud_slider(parent, "CLOUD DENSITY", CloudControl::Density, 8.71, 0.2, 100.0);
        spawn_cloud_slider(parent, "SUN HEIGHT °", CloudControl::SunHeight, -3.08, -90.0, 90.0);
        spawn_cloud_slider(parent, "SUN INTENSITY", CloudControl::SunIntensity, 20.67, 4.0, 40.0);
        spawn_cloud_slider(parent, "SKY INTENSITY", CloudControl::SkyIntensity, 2.33, 1.0, 4.0);
        spawn_cloud_slider(parent, "EXTINCTION", CloudControl::Extinction, 7.04, 4.01, 100.0);
        spawn_cloud_slider(parent, "SCATTERING", CloudControl::Scattering, 4.19, 4.0, 10.0);
        spawn_cloud_slider(parent, "PHASE G", CloudControl::PhaseG, 0.92, 0.8, 0.95);
        spawn_cloud_slider(parent, "SKY AMBIENT", CloudControl::Ambient, 1.0, 0.0, 1.0);
        spawn_cloud_slider(parent, "HORIZON FOG", CloudControl::Fog, 7.85, 0.0, 10.0);
        spawn_cloud_slider(parent, "MULTI SCATTER", CloudControl::MultiSamples, 4.22, 0.0, 7.0);
    });
}

fn spawn_cloud_slider(
    parent: &mut ChildSpawnerCommands,
    label: &str,
    control: CloudControl,
    value: f32,
    min: f32,
    max: f32,
) {
    parent.spawn((
        Node {
            width: percent(100),
            flex_direction: FlexDirection::Row,
            justify_content: JustifyContent::SpaceBetween,
            ..default()
        },
        children![
            (
                Text::new(label),
                TextFont {
                    font_size: FontSize::Px(12.0),
                    ..default()
                },
                TextColor(Color::srgb(0.78, 0.88, 1.0))
            ),
            (
                Text::new(format!("{value:.2}")),
                TextFont {
                    font_size: FontSize::Px(12.0),
                    ..default()
                },
                TextColor(Color::WHITE),
                CloudValueLabel(control)
            ),
        ],
    ));
    parent.spawn((
        Node {
            width: percent(100),
            height: px(22),
            align_items: AlignItems::Center,
            ..default()
        },
        BackgroundColor(Color::srgba(0.25, 0.38, 0.52, 0.9)),
        Slider {
            orientation: SliderOrientation::Horizontal,
            track_click: TrackClick::Drag,
        },
        SliderRange::new(min, max),
        SliderValue(value),
        control,
        children![(
            Node {
                width: px(14),
                height: px(20),
                position_type: PositionType::Absolute,
                left: percent(0),
                top: px(1),
                border_radius: BorderRadius::MAX,
                ..default()
            },
            SliderThumb,
            BackgroundColor(Color::srgb(0.35, 0.78, 1.0))
        )],
    ));
}

fn animate_clouds(
    time: Res<Time>,
    settings: Res<CloudSettings>,
    sky_entity: Single<
        (&MeshMaterial3d<SkyMaterial>, &mut Transform),
        (With<SkyDome>, Without<SkyCamera>, Without<SunLight>),
    >,
    camera: Single<&Transform, With<SkyCamera>>,
    sun: Single<
        (&mut DirectionalLight, &mut Transform),
        (With<SunLight>, Without<SkyDome>, Without<SkyCamera>),
    >,
    mut materials: ResMut<Assets<SkyMaterial>>,
) {
    let (sky_material_handle, mut sky_transform) = sky_entity.into_inner();
    let (mut sun_light, mut sun_transform) = sun.into_inner();
    let sun_direction = sun_direction_from_elevation(settings.sun_height);
    sun_light.illuminance = settings.sun_intensity * 500.0;
    sun_transform.rotation = Quat::from_rotation_arc(Vec3::NEG_Z, -sun_direction);
    let camera_position = camera.translation;
    sky_transform.translation = camera_position;
    if let Some(mut sky_material) = materials.get_mut(&sky_material_handle.0) {
        sky_material.params = Vec4::new(
            time.elapsed_secs(),
            settings.scale,
            settings.threshold,
            settings.edge,
        );
        sky_material.cloud_params =
            Vec4::new(settings.wind, settings.coverage, settings.detail, settings.cloud_density);
        sky_material.camera_position = camera_position.extend(0.0);
        sky_material.lighting = sun_direction.extend(settings.sun_intensity);
        sky_material.cloud_optics = Vec4::new(
            settings.extinction,
            settings.scattering,
            settings.phase_g,
            settings.ambient,
        );
        sky_material.cloud_sampling = Vec4::new(
            128.0,
            4.0,
            settings.multi_samples.round(),
            0.0,
        );
        sky_material.atmosphere = Vec4::new(settings.sky_intensity, 0.95, settings.fog, 20.0);
    }
    sky_transform.scale = Vec3::splat(settings.sky_radius);
}

#[derive(Component)]
struct SkyDome;

#[derive(Component)]
struct SunLight;

#[derive(Component)]
struct WeatherMapPreview;

fn toggle_weather_map_preview(
    keys: Res<ButtonInput<KeyCode>>,
    mut preview: Single<&mut Visibility, With<WeatherMapPreview>>,
    mut shown: Local<bool>,
) {
    if keys.just_pressed(KeyCode::F3) {
        *shown = !*shown;
        **preview = if *shown {
            Visibility::Visible
        } else {
            Visibility::Hidden
        };
    }
}

fn update_slider_thumbs(
    sliders: Query<(&SliderValue, &SliderRange, &Children), (With<Slider>, Changed<SliderValue>)>,
    thumbs: Query<Entity, With<SliderThumb>>,
    mut nodes: Query<&mut Node>,
) {
    for (value, range, children) in &sliders {
        let left = percent(range.thumb_position(value.0) * 100.0);
        for child in children.iter() {
            if thumbs.contains(child) {
                if let Ok(mut node) = nodes.get_mut(child) {
                    node.left = left;
                }
            }
        }
    }
}

fn update_cloud_labels(
    settings: Res<CloudSettings>,
    mut labels: Query<(&CloudValueLabel, &mut Text)>,
) {
    if !settings.is_changed() {
        return;
    }
    for (label, mut text) in &mut labels {
        let value = match label.0 {
            CloudControl::Scale => settings.scale,
            CloudControl::Threshold => settings.threshold,
            CloudControl::Edge => settings.edge,
            CloudControl::Wind => settings.wind,
            CloudControl::Coverage => settings.coverage,
            CloudControl::Detail => settings.detail,
            CloudControl::SkyRadius => settings.sky_radius,
            CloudControl::Density => settings.cloud_density,
            CloudControl::SunHeight => settings.sun_height,
            CloudControl::SunIntensity => settings.sun_intensity,
            CloudControl::SkyIntensity => settings.sky_intensity,
            CloudControl::Extinction => settings.extinction,
            CloudControl::Scattering => settings.scattering,
            CloudControl::PhaseG => settings.phase_g,
            CloudControl::Ambient => settings.ambient,
            CloudControl::Fog => settings.fog,
            CloudControl::MultiSamples => settings.multi_samples,
        };
        text.0 = format!("{value:.2}");
    }
}

fn update_fps_counter(time: Res<Time>, mut fps_text: Single<&mut Text, With<FpsCounter>>) {
    let fps = 1.0 / time.delta().as_secs_f32();
    **fps_text = Text::new(format!("FPS: {:.0}", fps));
}

fn control_camera(
    time: Res<Time>,
    mouse_motion: Res<bevy::input::mouse::AccumulatedMouseMotion>,
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    keys: Res<ButtonInput<KeyCode>>,
    mut cursor_options: Single<&mut CursorOptions, With<PrimaryWindow>>,
    camera: Single<(&mut Transform, &mut SkyCamera)>,
) {
    if keys.just_pressed(KeyCode::Escape) {
        cursor_options.grab_mode = CursorGrabMode::None;
        cursor_options.visible = true;
    }

    if mouse_buttons.just_pressed(MouseButton::Right) {
        cursor_options.grab_mode = CursorGrabMode::Locked;
        cursor_options.visible = false;
    }

    let (mut transform, mut camera_state) = camera.into_inner();
    if cursor_options.grab_mode == CursorGrabMode::Locked {
        let delta = mouse_motion.delta;
        camera_state.yaw -= delta.x * MOUSE_SENSITIVITY;
        camera_state.pitch = (camera_state.pitch - delta.y * MOUSE_SENSITIVITY).clamp(-1.52, 1.52);
        transform.rotation =
            Quat::from_euler(EulerRot::YXZ, camera_state.yaw, camera_state.pitch, 0.0);
    }

    let mut movement = Vec3::ZERO;
    if keys.pressed(KeyCode::KeyW) {
        movement += *transform.forward();
    }
    if keys.pressed(KeyCode::KeyS) {
        movement -= *transform.forward();
    }
    if keys.pressed(KeyCode::KeyD) {
        movement += *transform.right();
    }
    if keys.pressed(KeyCode::KeyA) {
        movement -= *transform.right();
    }
    if keys.pressed(KeyCode::Space) {
        movement += Vec3::Y;
    }
    if keys.pressed(KeyCode::ShiftLeft) || keys.pressed(KeyCode::ShiftRight) {
        movement -= Vec3::Y;
    }
    let speed = if keys.pressed(KeyCode::ControlLeft) {
        1500.0
    } else {
        100.0
    };
    transform.translation += movement.normalize_or_zero() * speed * time.delta_secs();
}
