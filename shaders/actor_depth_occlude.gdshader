shader_type canvas_item;

// V2.0 2.5D Pixel-Accurate Depth Occlusion Shader for Pre-Rendered 640x360 Isometric Scenes
// Attach to any Character / NPC / Prop Sprite2D (or AnimatedSprite2D).
// V2.0 depth_map RGBA contract:
//   A > 0.5  -> solid vertical occluder pixel (walls, railings, arches, trees, lanterns, statues)
//   A == 0.0 -> floor / stair tread (never occludes actors)
//   R * 510.0 + (B > 0.5 ? 1.0 : 0.0) = exact 1px ground-plane sort depth D = ground_y + elevation_z (511 = always-in-front)
//   G        -> occluder material tag:
//               0.0 = Hard solid (walls, stone railings, furniture -> full discard)
//               0.5 = Overhead canopy / roof eave -> Witchbrook 2x2 Bayer spirit-jade X-ray silhouette for player!
//               1.0 = Soft ankle foliage

uniform sampler2D depth_map : filter_nearest, repeat_disable;
uniform vec2 scene_size = vec2(640.0, 360.0);
uniform vec2 scene_origin = vec2(0.0, 0.0);
uniform float actor_depth = 0.0; // Set every frame from GDScript: position.y + elevation_z
uniform bool is_player = true;
uniform bool depth_v2 = true;
uniform bool depth_u16 = false; // V2.1 uint16 Depth16: D = R*256 + B (supports >510px canvases)
uniform vec3 xray_tint = vec3(0.518, 0.894, 0.847);

varying vec2 v_scene_uv;
varying vec4 v_mod;

void vertex() {
	v_mod = COLOR;
	vec2 world_pos = (MODEL_MATRIX * vec4(VERTEX, 0.0, 1.0)).xy;
	v_scene_uv = (world_pos - scene_origin) / scene_size;
}

void fragment() {
	vec4 col = texture(TEXTURE, UV);
	if (col.a < 0.01) {
		discard;
	}
	if (v_scene_uv.x >= 0.0 && v_scene_uv.x <= 1.0 && v_scene_uv.y >= 0.0 && v_scene_uv.y <= 1.0) {
		vec4 d = texture(depth_map, v_scene_uv);
		if (d.a > 0.5) {
			float d_px = depth_u16
				? (round(d.r * 255.0) * 256.0 + round(d.b * 255.0))
				: (d.r * 510.0 + ((depth_v2 && d.b > 0.5) ? 1.0 : 0.0));
			if (d_px > actor_depth) {
				if (depth_v2 && is_player && col.a > 0.55 && d.g > 0.35 && d.g < 0.70) {
					vec2 sp = floor(v_scene_uv * scene_size);
					if (mod(sp.x + sp.y, 2.0) < 0.5) {
						COLOR = vec4(mix(col.rgb, xray_tint, 0.56), 0.86) * v_mod;
					} else {
						discard;
					}
				} else {
					discard;
				}
			} else {
				COLOR = col * v_mod;
			}
		} else {
			COLOR = col * v_mod;
		}
	} else {
		COLOR = col * v_mod;
	}
}
