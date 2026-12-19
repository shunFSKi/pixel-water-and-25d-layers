shader_type canvas_item;

// Universal Witchbrook-Grade 2.5D Pixel-Art Water Shader for Godot 4
// Supports ALL 4 Water Archetypes in ONE drop-in shader via `water_map.r`:
//   R =   0 -> Dry land / bridge / rocks / boat / lily pads / lotuses (untouched)
//   R =  32 -> Beach Wet-Sand Swash Zone (rolling coastal surf climbs onto sand & wets it)
//   R =  96 -> Calm / Plunge Pool (7-FPS ripple refraction + waterfall splash halo + islet rings)
//   R = 128 -> Flowing Mountain Creek / River (7-FPS directional pebble refraction + 2:1 stream dashes)
//   R = 192 -> Coastal Ocean Surf (7-FPS multi-train rolling pixel waves + 2:1 parallel coastal wavelets)
//   R = 224 -> Frothy Rapid Drop (9-FPS tumbling whitewater cascade)
//   R = 255 -> Multi-Chute Cliff Waterfall (9-FPS vertical silky pixel ribbons + billowing plunge base)

uniform sampler2D water_map : filter_nearest, repeat_disable;
uniform vec2 scene_size = vec2(640.0, 360.0);
uniform float calm_fps = 7.0;
uniform float fast_fps = 9.0;

// Unit tangent/flow directions (defaults match standard 2:1 iso SW<->NE coast & NE->SW creek)
uniform vec2 coast_tangent  = vec2(0.8944, -0.4472);
uniform vec2 creek_flow_dir = vec2(-0.8944, 0.4472);
uniform vec2 rapid_flow_dir = vec2(0.65, 0.76);

// Mountain / Creek / Waterfall Palette
uniform vec3 foam_hi   : source_color = vec3(0.910, 0.965, 0.961);
uniform vec3 foam_mid  : source_color = vec3(0.722, 0.878, 0.863);
uniform vec3 aqua_strm : source_color = vec3(0.518, 0.761, 0.745);
uniform vec3 aqua_deep : source_color = vec3(0.337, 0.604, 0.620);

// Coastal Ocean / Wet-Sand Swash Palette
uniform vec3 sea_foam_hi  : source_color = vec3(0.878, 0.941, 0.925);
uniform vec3 sea_foam_mid : source_color = vec3(0.737, 0.871, 0.839);
uniform vec3 aqua_swsh    : source_color = vec3(0.502, 0.729, 0.667);
uniform vec3 caust_hi     : source_color = vec3(0.573, 0.792, 0.729);
uniform vec3 caust_spk    : source_color = vec3(0.792, 0.910, 0.886);
uniform vec3 wet_sand     : source_color = vec3(0.800, 0.667, 0.471);
uniform vec3 wet_sand2    : source_color = vec3(0.878, 0.753, 0.549);

varying vec4 v_mod;

void vertex() {
	v_mod = COLOR;
}

float px_hash(vec2 p) {
	vec3 p3 = fract(vec3(p.xyx) * 0.1031);
	p3 += dot(p3, p3.yzx + 33.33);
	return fract((p3.x + p3.y) * p3.z);
}

float bayer2(vec2 ip) {
	int ix = int(ip.x) & 1;
	int iy = int(ip.y) & 1;
	if (iy == 0) return (ix == 0) ? 0.0 : 0.5;
	return (ix == 0) ? 0.75 : 0.25;
}

void fragment() {
	vec2 px = floor(UV * scene_size);
	vec2 snapped_uv = (px + 0.5) / scene_size;
	vec4 base_col = texture(TEXTURE, snapped_uv);
	vec3 wm = texture(water_map, snapped_uv).rgb;
	int wtype = int(round(wm.r * 255.0));

	if (wtype < 16) {
		COLOR = base_col * v_mod;
	} else {
		float t_wrap = mod(TIME, 3600.0);
		float t7 = floor(t_wrap * calm_fps) / calm_fps;
		float t9 = floor(t_wrap * fast_fps) / fast_fps;
		float t3 = floor(t_wrap * 3.0) / 3.0; // Ultra-serene 3-FPS Mirror Pond cadence!
		float bay = bayer2(px);
		vec3 out_rgb = base_col.rgb;

		if (wtype >= 240) {
			// === 1) CLIFF WATERFALL (wtype == 255) ===
			float h_above = wm.g * 255.0 * 0.4;
			float edge_d = wm.b * 255.0 * 0.25;
			float y_fast = px.y - floor(t9 * 48.0);
			float y_mid  = px.y - floor(t9 * 30.0);
			float y_slow = px.y - floor(t9 * 18.0);
			float jet1 = sin(px.x * 0.72 + sin(px.x * 0.19) * 1.4) * 0.55 + sin(y_fast * 0.11 + px.x * 0.37) * 0.45;
			float jet2 = sin(px.x * 0.44 + 1.7) * 0.50 + sin(y_mid * 0.085 - px.x * 0.21) * 0.50;
			float droplet = sin(px.x * 1.15 + y_fast * 0.24) * cos(px.x * 0.63 - y_slow * 0.16);
			float splash_wob = sin(px.x * 0.32 + t9 * 6.5) * 2.3 + cos(px.x * 0.78 - t9 * 8.5) * 1.3;

			if (h_above < 6.5 + splash_wob) {
				out_rgb = (h_above < 3.6 + splash_wob * 0.65 || droplet > 0.12) ? foam_hi : foam_mid;
			} else if (edge_d < 1.7 && (jet2 > -0.10 || droplet > 0.20)) {
				out_rgb = (jet1 > 0.25) ? foam_hi : foam_mid;
			} else if (jet1 > 0.52 || (jet1 > 0.28 && droplet > 0.35)) {
				out_rgb = foam_hi;
			} else if (jet2 > 0.22 || (jet1 > 0.05 && bay < 0.5)) {
				out_rgb = foam_mid;
			} else if (jet2 > -0.28 + bay * 0.35) {
				out_rgb = aqua_strm;
			} else {
				out_rgb = aqua_deep;
			}
		} else if (wtype >= 210) {
			// === 2) FROTHY RAPID DROP (wtype == 224) ===
			vec2 rf = normalize(rapid_flow_dir);
			vec2 rp = vec2(rf.y, -rf.x);
			float u_rap = dot(px, rf) - floor(t9 * 32.0);
			float v_rap = dot(px, rp);
			float f1 = sin(u_rap * 0.18 + sin(v_rap * 0.42) * 1.6) * 0.55 + cos(v_rap * 0.68 - u_rap * 0.12) * 0.45;
			float f2 = sin(px.x * 0.62 + px.y * 0.55 - t9 * 10.0) * cos(px.x * 0.48 - px.y * 0.72);
			if (f1 > 0.35 || (f1 > 0.05 && f2 > 0.25)) {
				out_rgb = (f1 > 0.62 || f2 > 0.48) ? foam_hi : foam_mid;
			} else if (f1 > -0.15 + bay * 0.35) {
				out_rgb = aqua_strm;
			} else {
				out_rgb = aqua_deep;
			}
		} else if (wtype >= 80 && wtype <= 150) {
			// === 3) PLUNGE POOL (96) & FLOWING CREEK (128) ===
			bool is_creek = (wtype >= 112);
			float sdf = (wm.g * 255.0 - 64.0) * 0.5;
			float plunge_d = wm.b * 255.0 * 0.25;
			vec2 cf = normalize(creek_flow_dir);
			vec2 cb = vec2(cf.y, -cf.x);
			float u_flow = is_creek ? dot(px, cf) : (-px.x * 0.6 + px.y * 0.8);
			float v_bank = is_creek ? dot(px, cb) : (px.x * 0.8 + px.y * 0.6);

			float ring1 = 3.0 + fract(t7 * 0.75) * 14.0;
			float ring2 = 3.0 + fract(t7 * 0.75 + 0.5) * 14.0;
			float wob = sin(px.x * 0.24 + px.y * 0.18 + t7 * 5.0) * 2.2;
			float shore_ring = 1.4 + fract(t7 * 0.40 + u_flow * 0.014) * 3.2;
			float edge_mod = sin(u_flow * 0.24 - t7 * 2.8) * 0.65 + cos(v_bank * 0.31 + t7 * 1.6) * 0.35;

			bool is_calm_lake = (!is_creek && plunge_d >= 52.0);
			if (is_calm_lake) {
				// === 5) MIRROR POND (3-FPS Zen glass surface — 92% motionless mirror, zero surging surf!) ===
				float edge_pond = sin(px.x * 0.22 - t3 * 1.1) * 0.6 + cos(px.y * 0.28 + t3 * 0.8) * 0.4;
				if (sdf < 1.25 && edge_pond > 0.68) {
					out_rgb = clamp(base_col.rgb + vec3(18.0, 24.0, 22.0) / 255.0, 0.0, 1.0);
				} else {
					bool drew_glint = false;
					if (sdf > 2.8) {
						float ly = px.y * 0.68 + sin(px.x * 0.055 + t3 * 0.45) * 1.15;
						float lx = px.x * 0.11 - t3 * 0.65 + sin(px.y * 0.21) * 1.4;
						float cg = sin(ly) * (0.5 + 0.5 * sin(lx)) * cos(px.x * 0.042 - px.y * 0.075 + t3 * 0.35);
						if (cg > 0.945) {
							vec3 boost = (cg > 0.978 && px_hash(px) > 0.55) ? vec3(44.0, 54.0, 50.0) : vec3(20.0, 28.0, 25.0);
							out_rgb = clamp(base_col.rgb + boost / 255.0, 0.0, 1.0);
							drew_glint = true;
						}
					}
					if (!drew_glint) {
						bool is_refl = (sdf >= 1.2 && sdf < 18.0 && (base_col.r + base_col.g + base_col.b) * 255.0 < 260.0);
						float breeze = sin(px.y * 0.34 - t3 * 0.95 + sin(px.x * 0.06 + t3 * 0.3) * 1.6);
						float dx = 0.0;
						if (is_refl) {
							dx = (breeze > 0.78) ? 1.0 : ((breeze < -0.82) ? -1.0 : 0.0);
						} else if (sdf >= 3.0 && breeze > 0.92) {
							dx = 1.0;
						}
						if (dx != 0.0) {
							vec2 s_uv = (vec2(clamp(px.x + dx, 0.0, scene_size.x - 1.0), px.y) + 0.5) / scene_size;
							int s_wt = int(round(texture(water_map, s_uv).r * 255.0));
							out_rgb = (s_wt == wtype) ? texture(TEXTURE, s_uv).rgb : base_col.rgb;
						}
					}
				}
			} else if (!is_creek && plunge_d < 4.5 + wob * 0.6) {
				out_rgb = (plunge_d < 2.5 + wob * 0.4) ? foam_hi : foam_mid;
			} else if (!is_creek && plunge_d < 22.0 && (abs(plunge_d - ring1) < 1.05 || abs(plunge_d - ring2) < 0.95) && sin(px.x * 0.35 + px.y * 0.25) > -0.15) {
				out_rgb = (plunge_d < 13.0) ? foam_mid : aqua_strm;
			} else if (sdf < 1.15 && edge_mod > 0.18) {
				out_rgb = (!is_creek && edge_mod > 0.55) ? foam_mid : aqua_strm;
			} else if (abs(sdf - shore_ring) < 0.60 && sdf < 4.5 && edge_mod > 0.38) {
				out_rgb = aqua_strm;
			} else {
				bool drew_dash = false;
				if (is_creek && sdf > 2.2) {
					float s_v = v_bank * 0.52 + sin(u_flow * 0.06 - t7 * 1.4) * 1.2;
					float s_u = u_flow * 0.12 - t7 * 2.8 + sin(v_bank * 0.20) * 1.5;
					float sv = sin(s_v) * (0.55 + 0.45 * sin(s_u));
					if (sv > 0.87) {
						out_rgb = (sv > 0.94) ? foam_mid : aqua_strm;
						drew_dash = true;
					}
				} else if (!is_creek && sdf > 3.0) {
					if (sin(plunge_d * 0.55 - t7 * 3.2) * cos(px.x * 0.14 + px.y * 0.12) > 0.84) {
						out_rgb = aqua_strm;
						drew_dash = true;
					}
				}
				if (!drew_dash) {
					float rip = is_creek
						? sin(u_flow * 0.26 - t7 * 4.2 + sin(v_bank * 0.18) * 1.6)
						: sin(plunge_d * 0.45 - t7 * 3.8 + px.x * 0.08);
					float dx = is_creek ? ((rip > 0.58) ? -1.0 : ((rip < -0.58) ? 1.0 : 0.0)) : ((rip > 0.62) ? 1.0 : ((rip < -0.62) ? -1.0 : 0.0));
					vec2 s_uv = (vec2(clamp(px.x + dx, 0.0, scene_size.x - 1.0), px.y) + 0.5) / scene_size;
					int s_wt = int(round(texture(water_map, s_uv).r * 255.0));
					out_rgb = (s_wt == wtype) ? texture(TEXTURE, s_uv).rgb : base_col.rgb;
				}
			}
		} else {
			// === 4) COASTAL OCEAN (192) & WET-SAND SWASH (32) ===
			float sdf = (wm.g * 255.0 - 64.0) * 0.5;
			float obs_d = wm.b * 255.0 * 0.25;
			vec2 ct = normalize(coast_tangent);
			vec2 cn = vec2(-ct.y, ct.x);
			float u = dot(px, ct);
			float v_perp = dot(px, cn);
			float wiggle = sin(u * 0.048 + t7 * 0.85) * 2.1 + sin(u * 0.125 - t7 * 0.55) * 1.05;
			float raw_phase = fract(t7 * 0.21 + sin(u * 0.018) * 0.07);
			float surge;
			if (raw_phase < 0.38) {
				float s = raw_phase / 0.38;
				surge = 1.0 - (1.0 - s) * (1.0 - s);
			} else if (raw_phase < 0.50) {
				surge = 1.0 - (raw_phase - 0.38) * 0.4;
			} else {
				float s = (raw_phase - 0.50) / 0.50;
				surge = 0.95 * (1.0 - s * s * (3.0 - 2.0 * s));
			}
			float edge_sdf = 2.5 - surge * 9.7 + wiggle;
			float wet_edge = -8.0 + wiggle * 0.65;
			float p2 = fract(t7 * 0.21 + 0.48 + sin(u * 0.024) * 0.06);
			float crest2_sdf = 34.0 - p2 * 33.0 + wiggle * 1.15;
			float p3 = fract(t7 * 0.21 + 0.14 + sin(u * 0.020) * 0.05);
			float crest3_sdf = 68.0 - p3 * 44.0 + wiggle * 1.3;
			float lace_val = (sin((px.x + floor(t7 * 2.5)) * 0.42 + px.y * 0.28)
				+ cos(px.x * 0.26 - (px.y + floor(t7 * 2.0)) * 0.48)) * 0.5;

			if (wtype < 64) {
				if (sdf >= edge_sdf) {
					float db = sdf - edge_sdf;
					if (db < 1.85) out_rgb = sea_foam_hi;
					else if (db < 3.6 && lace_val > -0.1 + bay * 0.5) out_rgb = sea_foam_mid;
					else if (db < 5.2 && lace_val > 0.38) out_rgb = sea_foam_hi;
					else out_rgb = aqua_swsh;
				} else if (sdf >= wet_edge) {
					float dry_t = (edge_sdf - sdf) / max(1.0, edge_sdf - wet_edge);
					if (dry_t < 0.55 + bay * 0.22) out_rgb = wet_sand;
					else if (dry_t < 0.85 + bay * 0.18) out_rgb = wet_sand2;
				}
			} else {
				float dist_edge = sdf - edge_sdf;
				float d2 = abs(sdf - crest2_sdf);
				float ring_r = 1.4 + fract(t7 * 0.45 + u * 0.012) * 4.2;
				if (dist_edge < 0.0) out_rgb = wet_sand;
				else if (dist_edge < 1.9) out_rgb = sea_foam_hi;
				else if (dist_edge < 5.5 && lace_val > 0.15 + (dist_edge - 1.9) * 0.12) out_rgb = (lace_val > 0.48) ? sea_foam_hi : sea_foam_mid;
				else if (p2 > 0.12 && p2 < 0.96 && d2 < 2.1 && ((d2 < 1.15 && lace_val > -0.35) || lace_val > 0.08)) out_rgb = (d2 < 1.15 && lace_val > -0.35) ? sea_foam_hi : sea_foam_mid;
				else if (p2 > 0.25 && (sdf - crest2_sdf) > 0.0 && (sdf - crest2_sdf) < 5.5 && lace_val > 0.45) out_rgb = sea_foam_mid;
				else if (obs_d < 6.5 && (obs_d < 1.35 || (abs(obs_d - ring_r) < 0.85 && lace_val > -0.10))) out_rgb = (obs_d < 1.6) ? sea_foam_hi : sea_foam_mid;
				else if (abs(sdf - crest3_sdf) < 1.15 && lace_val > 0.28) out_rgb = (lace_val > 0.52) ? caust_spk : caust_hi;
				else {
					float wave_u = u * 0.085 + sin(v_perp * 0.16) * 1.3;
					float wave_v = v_perp * 0.48 - t7 * 1.55 + sin(u * 0.05) * 1.15;
					float w_crest = sin(wave_v) * (0.52 + 0.48 * sin(wave_u + sin(wave_v * 0.35)));
					float w_crest2 = sin(v_perp * 0.29 - t7 * 1.05 + u * 0.025) * cos(u * 0.068 - t7 * 0.35);
					if (sdf > 5.0 && (w_crest > 0.86 || w_crest2 > 0.82)) {
						out_rgb = (w_crest > 0.94 && px_hash(px) > 0.45) ? caust_spk : caust_hi;
					} else {
						float rip = sin(px.y * 0.32 + t7 * 3.2 + px.x * 0.07);
						float dx = (rip > 0.55) ? 1.0 : ((rip < -0.55) ? -1.0 : 0.0);
						vec2 s_uv = (vec2(clamp(px.x + dx, 0.0, scene_size.x - 1.0), px.y) + 0.5) / scene_size;
						int s_wt = int(round(texture(water_map, s_uv).r * 255.0));
						out_rgb = (s_wt >= 160 && s_wt <= 205) ? texture(TEXTURE, s_uv).rgb : base_col.rgb;
					}
				}
			}
		}
		COLOR = vec4(out_rgb, base_col.a) * v_mod;
	}
}
