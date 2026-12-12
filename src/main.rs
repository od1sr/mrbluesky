use bevy::{
    material::specialize::SpecializedMeshPipelineError,
    mesh::MeshVertexBufferLayoutRef,
    pbr::{MaterialPipeline, MaterialPipelineKey},
    prelude::*,
    reflect::TypePath,
    render::render_resource::{AsBindGroup, RenderPipelineDescriptor},
    shader::ShaderRef,
    text::FontSize,
    ui_widgets::{
        Slider, SliderOrientation, SliderRange, SliderThumb, SliderValue, TrackClick, ValueChange,
        slider_self_update,
    },
    window::{CursorGrabMode, CursorOptions, PrimaryWindow},
};

const SKY_SHADER: &str = "shaders/sky.wgsl";
// Keep the sky dome behind the full cloud sheet so it cannot hide distant clouds.
const DEFAULT_SKY_RADIUS: f32 = 45_000.0;
const CLOUD_PLANE_SIZE: f32 = 60_000.0;
const CAMERA_FAR: f32 = 100_000.0;
const MOUSE_SENSITIVITY: f32 = 0.0025;

fn main() {
    App::new()
        .add_plugins((
            DefaultPlugins.set(WindowPlugin {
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
                animate_clouds,
                control_camera,
                update_fps_counter,
                update_slider_thumbs,
                update_cloud_labels,
            ),
        )
        .run();
}

#[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
struct SkyMaterial {
    #[uniform(0)]
    params: Vec4,
    #[uniform(1)]
    cloud_params: Vec4,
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
}

impl Default for CloudSettings {
    fn default() -> Self {
        Self {
            scale: 19.0,
            threshold: 0.53,
            edge: 0.09,
            wind: 0.055,
            coverage: 0.78,
            detail: 0.13,
            sky_radius: DEFAULT_SKY_RADIUS,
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
    }
}

impl Material for SkyMaterial {
    fn fragment_shader() -> ShaderRef {
        SKY_SHADER.into()
    }

    fn alpha_mode(&self) -> AlphaMode {
        if self.cloud_params.w > 0.5 {
            AlphaMode::Blend
        } else {
            AlphaMode::Opaque
        }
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

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<SkyMaterial>>,
    asset_server: Res<AssetServer>,
) {
    let sky_material = materials.add(SkyMaterial {
        params: Vec4::ZERO,
        cloud_params: Vec4::ZERO,
    });
    let cloud_material = materials.add(SkyMaterial {
        params: Vec4::ZERO,
        cloud_params: Vec4::new(0.055, 0.78, 0.13, 1.0),
    });

    commands.spawn((
        Name::new("Procedural sky dome"),
        Mesh3d(meshes.add(Sphere::new(1.0).mesh().uv(128, 64))),
        MeshMaterial3d(sky_material),
        SkyDome,
        Transform::from_scale(Vec3::splat(DEFAULT_SKY_RADIUS)),
    ));

    commands.spawn((
        Name::new("World-space cloud layer"),
        Mesh3d(
            meshes.add(
                Plane3d::default()
                    .mesh()
                    .size(CLOUD_PLANE_SIZE, CLOUD_PLANE_SIZE),
            ),
        ),
        MeshMaterial3d(cloud_material),
        CloudLayer,
        Transform::from_xyz(0.0, 180.0, 0.0),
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
                padding: UiRect::all(px(14)),
                flex_direction: FlexDirection::Column,
                row_gap: px(8),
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
        spawn_cloud_slider(parent, "CLOUD SCALE", CloudControl::Scale, 19.0, 10.0, 32.0);
        spawn_cloud_slider(parent, "COVERAGE", CloudControl::Coverage, 0.78, 0.0, 1.0);
        spawn_cloud_slider(
            parent,
            "EDGE SOFTNESS",
            CloudControl::Edge,
            0.09,
            0.015,
            0.16,
        );
        spawn_cloud_slider(parent, "WIND SPEED", CloudControl::Wind, 0.055, 0.0, 0.16);
        spawn_cloud_slider(parent, "DETAIL", CloudControl::Detail, 0.13, 0.0, 0.24);
        spawn_cloud_slider(
            parent,
            "SKY RADIUS",
            CloudControl::SkyRadius,
            DEFAULT_SKY_RADIUS,
            43_000.0,
            80_000.0,
        );
        spawn_cloud_slider(
            parent,
            "CLOUD THRESHOLD",
            CloudControl::Threshold,
            0.53,
            0.0,
            1.0,
        );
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
    sky_entity: Single<(&MeshMaterial3d<SkyMaterial>, &mut Transform), With<SkyDome>>,
    cloud_entity: Single<&MeshMaterial3d<SkyMaterial>, With<CloudLayer>>,
    mut materials: ResMut<Assets<SkyMaterial>>,
) {
    let (sky_material_handle, mut sky_transform) = sky_entity.into_inner();
    if let Some(mut sky_material) = materials.get_mut(&sky_material_handle.0) {
        sky_material.params = Vec4::new(
            time.elapsed_secs(),
            settings.scale,
            settings.threshold,
            settings.edge,
        );
    }
    sky_transform.scale = Vec3::splat(settings.sky_radius);

    if let Some(mut material) = materials.get_mut(&cloud_entity.0) {
        material.params = Vec4::new(
            time.elapsed_secs(),
            settings.scale,
            settings.threshold,
            settings.edge,
        );
        material.cloud_params = Vec4::new(settings.wind, settings.coverage, settings.detail, 1.0);
    }
}

#[derive(Component)]
struct CloudLayer;

#[derive(Component)]
struct SkyDome;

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
        150.0
    } else {
        18.0
    };
    transform.translation += movement.normalize_or_zero() * speed * time.delta_secs();
}
