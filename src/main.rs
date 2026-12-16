use bevy::{
    asset::RenderAssetUsages,
    core_pipeline::{schedule::Core3d, Core3dSystems, FullscreenShader},
    image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor},
    material::specialize::SpecializedMeshPipelineError,
    mesh::MeshVertexBufferLayoutRef,
    pbr::{MaterialPipeline, MaterialPipelineKey},
    prelude::*,
    reflect::TypePath,
    render::render_resource::{
        AsBindGroup, BindGroup, BindGroupEntries, BindGroupLayoutDescriptor,
        BindGroupLayoutEntries, CachedRenderPipelineId, ColorTargetState, ColorWrites,
        Extent3d, FragmentState, Operations, PipelineCache, RenderPassColorAttachment,
        RenderPassDescriptor, RenderPipelineDescriptor, Sampler, SamplerBindingType,
        SamplerDescriptor, ShaderStages, ShaderType, TextureDimension, TextureFormat,
        TextureSampleType, TextureViewId,
    },
    render::{
        extract_component::{
            ComponentUniforms, DynamicUniformIndex, ExtractComponent, ExtractComponentPlugin,
            UniformComponentPlugin,
        },
        render_resource::binding_types::{sampler, texture_2d, uniform_buffer},
        renderer::{RenderContext, RenderDevice, ViewQuery},
        view::ViewTarget,
        RenderApp, RenderStartup,
    },
    shader::ShaderRef,
    text::FontSize,
    ui_widgets::{
        Slider, SliderOrientation, SliderRange, SliderThumb, SliderValue, TrackClick, ValueChange,
        slider_self_update,
    },
    window::{CursorGrabMode, CursorOptions, PrimaryWindow},
    winit::{UpdateMode, WinitSettings},
};
use std::time::Duration;

const SKY_SHADER: &str = "shaders/sky.wgsl";
const GOD_RAYS_SHADER: &str = "shaders/god_rays.wgsl";
// The sky dome is centered on the camera and also bounds the cloud ray march.
const DEFAULT_SKY_RADIUS: f32 = 941_485.0;
const CAMERA_FAR: f32 = 1_400_000.0;
const MOUSE_SENSITIVITY: f32 = 0.0025;

#[derive(Component, Clone, Copy, ExtractComponent, ShaderType)]
struct GodRaysSettings {
    sun_uv: Vec2,
    intensity: f32,
    _padding: f32,
}

struct GodRaysPlugin;

impl Plugin for GodRaysPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins((
            ExtractComponentPlugin::<GodRaysSettings>::default(),
            UniformComponentPlugin::<GodRaysSettings>::default(),
        ));

        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app.add_systems(RenderStartup, init_god_rays_pipeline);
        render_app.add_systems(
            Core3d,
            god_rays_post_process.in_set(Core3dSystems::PostProcess),
        );
    }
}

#[derive(Resource)]
struct GodRaysPipeline {
    layout: BindGroupLayoutDescriptor,
    sampler: Sampler,
    pipeline_id: CachedRenderPipelineId,
}

#[derive(Default)]
struct GodRaysBindGroupCache(Option<(TextureViewId, BindGroup)>);

fn init_god_rays_pipeline(
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    asset_server: Res<AssetServer>,
    fullscreen_shader: Res<FullscreenShader>,
    pipeline_cache: Res<PipelineCache>,
) {
    let layout = BindGroupLayoutDescriptor::new(
        "god_rays_bind_group_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::FRAGMENT,
            (
                texture_2d(TextureSampleType::Float { filterable: true }),
                sampler(SamplerBindingType::Filtering),
                uniform_buffer::<GodRaysSettings>(true),
            ),
        ),
    );
    let sampler = render_device.create_sampler(&SamplerDescriptor::default());
    let shader = asset_server.load(GOD_RAYS_SHADER);
    let pipeline_id = pipeline_cache.queue_render_pipeline(RenderPipelineDescriptor {
        label: Some("god_rays_pipeline".into()),
        layout: vec![layout.clone()],
        vertex: fullscreen_shader.to_vertex_state(),
        fragment: Some(FragmentState {
            shader,
            targets: vec![Some(ColorTargetState {
                format: TextureFormat::Rgba8UnormSrgb,
                blend: None,
                write_mask: ColorWrites::ALL,
            })],
            ..default()
        }),
        ..default()
    });
    commands.insert_resource(GodRaysPipeline {
        layout,
        sampler,
        pipeline_id,
    });
}

fn god_rays_post_process(
    view: ViewQuery<(
        &ViewTarget,
        &GodRaysSettings,
        &DynamicUniformIndex<GodRaysSettings>,
    )>,
    post_process_pipeline: Option<Res<GodRaysPipeline>>,
    pipeline_cache: Res<PipelineCache>,
    settings_uniforms: Res<ComponentUniforms<GodRaysSettings>>,
    mut cache: Local<GodRaysBindGroupCache>,
    mut ctx: RenderContext,
) {
    let Some(post_process_pipeline) = post_process_pipeline else {
        return;
    };
    let (view_target, settings, settings_index) = view.into_inner();
    if settings.intensity <= 0.0001 {
        return;
    }
    let Some(pipeline) = pipeline_cache.get_render_pipeline(post_process_pipeline.pipeline_id)
    else {
        return;
    };
    let Some(settings_binding) = settings_uniforms.uniforms().binding() else {
        return;
    };
    let post_process = view_target.post_process_write();
    let bind_group = match &mut cache.0 {
        Some((texture_id, bind_group)) if post_process.source.id() == *texture_id => bind_group,
        cached => {
            let bind_group = ctx.render_device().create_bind_group(
                "god_rays_bind_group",
                &pipeline_cache.get_bind_group_layout(&post_process_pipeline.layout),
                &BindGroupEntries::sequential((
                    post_process.source,
                    &post_process_pipeline.sampler,
                    settings_binding.clone(),
                )),
            );
            let (_, bind_group) = cached.insert((post_process.source.id(), bind_group));
            bind_group
        }
    };
    let mut render_pass = ctx
        .command_encoder()
        .begin_render_pass(&RenderPassDescriptor {
            label: Some("god_rays_post_process"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: post_process.destination,
                depth_slice: None,
                resolve_target: None,
                ops: Operations::default(),
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
    render_pass.set_pipeline(pipeline);
    render_pass.set_bind_group(0, bind_group, &[settings_index.index()]);
    render_pass.draw(0..3, 0..1);
}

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
            GodRaysPlugin,
        ))
        .insert_resource(ClearColor(Color::srgb(0.34, 0.58, 0.86)))
        .init_resource::<CloudSettings>()
        .init_resource::<PauseState>()
        .add_observer(slider_self_update)
        .add_observer(apply_cloud_slider)
        .add_systems(Startup, setup)
        .add_systems(
            Update,
            (
                toggle_game_pause,
                control_camera,
                toggle_weather_map_preview,
                animate_clouds,
                update_fps_counter,
                update_slider_thumbs,
                update_cloud_labels,
                update_god_ray_settings,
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
    cirrus_density: f32,
    view_samples: f32,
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
            cirrus_density: 5.0,
            view_samples: 128.0,
            multi_samples: 3.0,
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
    CirrusDensity,
    ViewSamples,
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
        CloudControl::CirrusDensity => settings.cirrus_density = change.value,
        CloudControl::ViewSamples => settings.view_samples = change.value,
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
fn generate_cloud_noise_volume() -> Image {
    let data = include_bytes!("../assets/textures/LowFrequency3DTexture.rgba").to_vec();
    make_tiled_noise_image(data, CLOUD_NOISE_SIZE, CLOUD_NOISE_SIZE, CLOUD_NOISE_SIZE, TextureDimension::D3)
}

fn generate_high_noise_volume() -> Image {
    let data = include_bytes!("../assets/textures/HighFrequency3DTexture.rgba").to_vec();
    make_tiled_noise_image(data, HIGH_NOISE_SIZE, HIGH_NOISE_SIZE, HIGH_NOISE_SIZE, TextureDimension::D3)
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
    let weather_map: Handle<Image> = asset_server.load("textures/weathermap.png");
    let sky_material = materials.add(SkyMaterial {
        params: Vec4::new(0.0, 21.42, 0.40, 0.80),
        cloud_params: Vec4::new(0.75, 0.90, 0.24, 8.71),
        camera_position: Vec4::ZERO,
        lighting: sun_direction_from_elevation(-3.08).extend(20.67),
        noise_volume,
        high_noise_volume,
        weather_map: weather_map.clone(),
        cloud_optics: Vec4::new(7.04, 4.19, 0.92, 0.85),
        cloud_sampling: Vec4::new(128.0, 0.0, 3.0, 0.0),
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
        ImageNode::new(weather_map.clone()),
        Visibility::Hidden,
        WeatherMapPreview,
    ));

    commands.spawn((
        Name::new("Procedural sky and volumetric clouds"),
        Mesh3d(meshes.add(Sphere::new(1.0).mesh().uv(256, 128))),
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
        Transform::from_xyz(0.0, -100.0, 0.0),
        SkyCamera {
            yaw: 0.0,
            pitch: 0.0,
        },
        GodRaysSettings {
            sun_uv: Vec2::splat(-1.0),
            intensity: 0.22,
            _padding: 0.0,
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
        Name::new("Paused overlay"),
        Text::new("PAUSED\nPress P to resume"),
        TextFont {
            font_size: FontSize::Px(36.0),
            ..default()
        },
        TextColor(Color::WHITE),
        Node {
            position_type: PositionType::Absolute,
            left: percent(50),
            top: percent(50),
            ..default()
        },
        Visibility::Hidden,
        PauseOverlay,
    ));

    commands.spawn((
        WorldAssetRoot(asset_server.load(GltfAssetLabel::Scene(0).from_asset("models/hills.glb"))),
        Transform::from_xyz(0.0, -115.0, 0.0),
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
        spawn_cloud_slider(parent, "CIRRUS DENSITY", CloudControl::CirrusDensity, 5.0, 0.0, 100.0);
        spawn_cloud_slider(parent, "SUN HEIGHT °", CloudControl::SunHeight, -3.08, -90.0, 90.0);
        spawn_cloud_slider(parent, "SUN INTENSITY", CloudControl::SunIntensity, 20.67, 4.0, 40.0);
        spawn_cloud_slider(parent, "SKY INTENSITY", CloudControl::SkyIntensity, 2.33, 1.0, 4.0);
        spawn_cloud_slider(parent, "EXTINCTION", CloudControl::Extinction, 7.04, 4.01, 100.0);
        spawn_cloud_slider(parent, "SCATTERING", CloudControl::Scattering, 4.19, 4.0, 10.0);
        spawn_cloud_slider(parent, "PHASE G", CloudControl::PhaseG, 0.92, 0.8, 0.95);
        spawn_cloud_slider(parent, "SKY AMBIENT", CloudControl::Ambient, 1.0, 0.0, 1.0);
        spawn_cloud_slider(parent, "HORIZON FOG", CloudControl::Fog, 7.85, 0.0, 10.0);
        spawn_cloud_slider(parent, "VIEW SAMPLES", CloudControl::ViewSamples, 128.0, 0.0, 512.0);
        spawn_cloud_slider(parent, "MULTI SCATTER", CloudControl::MultiSamples, 3.0, 0.0, 3.0);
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
    pause: Res<PauseState>,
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
    mut elapsed: Local<f32>,
) {
    if !pause.paused {
        *elapsed += time.delta_secs();
    }
    let (sky_material_handle, mut sky_transform) = sky_entity.into_inner();
    let (mut sun_light, mut sun_transform) = sun.into_inner();
    let sun_direction = sun_direction_from_elevation(settings.sun_height);
    sun_light.illuminance = settings.sun_intensity * 500.0;
    sun_transform.rotation = Quat::from_rotation_arc(Vec3::NEG_Z, -sun_direction);
    let camera_position = camera.translation;
    sky_transform.translation = camera_position;
    if let Some(mut sky_material) = materials.get_mut(&sky_material_handle.0) {
        sky_material.params = Vec4::new(
            *elapsed,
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
            settings.view_samples.round(),
            4.0,
            settings.multi_samples.round(),
            settings.cirrus_density,
        );
        sky_material.atmosphere = Vec4::new(settings.sky_intensity, 0.95, settings.fog, 20.0);
    }
    sky_transform.scale = Vec3::splat(settings.sky_radius);
}

fn update_god_ray_settings(
    settings: Res<CloudSettings>,
    camera: Single<(&Camera, &GlobalTransform, &mut GodRaysSettings), With<SkyCamera>>,
) {
    let (camera, camera_transform, mut god_rays) = camera.into_inner();
    let sun_direction = sun_direction_from_elevation(settings.sun_height);
    let sun_position = camera_transform.translation() + sun_direction * 100_000.0;
    let Some(viewport_size) = camera.logical_viewport_size() else {
        god_rays.intensity = 0.0;
        return;
    };
    match camera.world_to_viewport(camera_transform, sun_position) {
        Ok(position) => {
            god_rays.sun_uv = position / viewport_size;
            god_rays.intensity = 0.22;
        }
        Err(_) => {
            god_rays.sun_uv = Vec2::splat(-1.0);
            god_rays.intensity = 0.0;
        }
    }
}

#[derive(Component)]
struct SkyDome;

#[derive(Component)]
struct SunLight;

#[derive(Component)]
struct WeatherMapPreview;

#[derive(Resource, Default)]
struct PauseState {
    paused: bool,
    resume_focused_mode: Option<UpdateMode>,
    resume_unfocused_mode: Option<UpdateMode>,
}

#[derive(Component)]
struct PauseOverlay;

fn toggle_game_pause(
    keys: Res<ButtonInput<KeyCode>>,
    mut pause: ResMut<PauseState>,
    mut overlay: Single<&mut Visibility, With<PauseOverlay>>,
    mut winit_settings: ResMut<WinitSettings>,
) {
    if keys.just_pressed(KeyCode::KeyP) {
        pause.paused = !pause.paused;
        if pause.paused {
            pause.resume_focused_mode = Some(winit_settings.focused_mode);
            pause.resume_unfocused_mode = Some(winit_settings.unfocused_mode);
            let idle_mode = UpdateMode::reactive(Duration::MAX);
            winit_settings.focused_mode = idle_mode;
            winit_settings.unfocused_mode = idle_mode;
        } else {
            if let Some(mode) = pause.resume_focused_mode.take() {
                winit_settings.focused_mode = mode;
            }
            if let Some(mode) = pause.resume_unfocused_mode.take() {
                winit_settings.unfocused_mode = mode;
            }
        }
        **overlay = if pause.paused {
            Visibility::Visible
        } else {
            Visibility::Hidden
        };
    }
}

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
            CloudControl::CirrusDensity => settings.cirrus_density,
            CloudControl::ViewSamples => settings.view_samples,
            CloudControl::MultiSamples => settings.multi_samples,
        };
        text.0 = format!("{value:.2}");
    }
}

fn update_fps_counter(
    time: Res<Time>,
    mut fps_text: Single<&mut Text, With<FpsCounter>>,
    camera: Single<&Transform, With<SkyCamera>>,
) {
    let fps = 1.0 / time.delta().as_secs_f32();
    let position = camera.translation;
    **fps_text = Text::new(format!(
        "FPS: {:.0}\nPOS: {:.1}, {:.1}, {:.1}",
        fps, position.x, position.y, position.z
    ));
}

fn control_camera(
    pause: Res<PauseState>,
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

    if pause.paused {
        return;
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
