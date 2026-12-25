// The 3-D view. Units are kilometres in the J2000 ecliptic frame (parsecs in the
// star view). Everything is drawn relative to the focused body, so positions stay
// exact from a spacecraft a few hundred km away to the edge of the planets.
import * as THREE from "three";

const AU = 149597870.7;
const DEG = Math.PI / 180;
const SKY_KM = 1e13;          // radius the background stars are drawn at, beyond everything else
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));

// ------------------------------------------------------------------ sampling
export function sample(seg, t) {
  // cubic Hermite interpolation of positions (km) with velocities (km/s)
  const ts = seg.t;
  if (!ts.length || t < ts[0] || t > ts[ts.length - 1]) return null;
  let lo = 0, hi = ts.length - 1;
  while (hi - lo > 1) {
    const m = (lo + hi) >> 1;
    if (ts[m] > t) hi = m; else lo = m;
  }
  const h = ts[hi] - ts[lo] || 1;
  const s = (t - ts[lo]) / h, s2 = s * s, s3 = s2 * s;
  const a = 2 * s3 - 3 * s2 + 1, b = s3 - 2 * s2 + s, c = -2 * s3 + 3 * s2, d = s3 - s2;
  const out = [0, 0, 0];
  for (let k = 0; k < 3; k++) {
    out[k] = a * seg.p[lo][k] + b * h * 86400 * seg.v[lo][k] + c * seg.p[hi][k] + d * h * 86400 * seg.v[hi][k];
  }
  return out;
}

// ------------------------------------------------------------------- shaders
const LOG_V = "#include <common>\n#include <logdepthbuf_pars_vertex>\n";
const LOG_F = "#include <common>\n#include <logdepthbuf_pars_fragment>\n";

function planetMaterial(opts) {
  return new THREE.ShaderMaterial({
    uniforms: {
      map: { value: null }, night: { value: null }, hasMap: { value: 0 }, hasNight: { value: 0 },
      colour: { value: new THREE.Color(opts.color) }, sunDir: { value: new THREE.Vector3(1, 0, 0) },
      atmosphere: { value: new THREE.Color(opts.atmosphere || "#000000") },
      haze: { value: opts.haze || 0 },
      ringNormal: { value: new THREE.Vector3(0, 0, 1) }, centre: { value: new THREE.Vector3() },
      ringMap: { value: null }, ringInner: { value: 0 }, ringOuter: { value: 0 }, lift: { value: 0 },
    },
    vertexShader: LOG_V + `
      varying vec2 vUv; varying vec3 vN; varying vec3 vW;
      void main() {
        vUv = uv;
        vN = normalize(mat3(modelMatrix) * normal);
        vec4 w = modelMatrix * vec4(position, 1.0);
        vW = w.xyz;
        gl_Position = projectionMatrix * viewMatrix * w;
        #include <logdepthbuf_vertex>
      }`,
    fragmentShader: LOG_F + `
      uniform sampler2D map, night, ringMap; uniform float hasMap, hasNight, haze, ringInner, ringOuter, lift;
      uniform vec3 colour, sunDir, atmosphere, ringNormal, centre;
      varying vec2 vUv; varying vec3 vN; varying vec3 vW;
      void main() {
        #include <logdepthbuf_fragment>
        vec3 base = colour;
        if (hasMap > 0.5) base = texture2D(map, vUv).rgb;
        float mu = dot(normalize(vN), sunDir);
        float day = max(mu, 0.0);
        if (ringOuter > 0.0) {                       // shadow of the rings on the globe
          float d = dot(sunDir, ringNormal);
          if (abs(d) > 1e-4) {
            float s = dot(centre - vW, ringNormal) / d;
            if (s > 0.0) {
              float r = length(vW + sunDir * s - centre);
              if (r > ringInner && r < ringOuter)
                day *= 1.0 - 0.85 * texture2D(ringMap, vec2((r - ringInner) / (ringOuter - ringInner), 0.5)).a;
            }
          }
        }
        vec3 c = base * (day * 1.08 + 0.018) + atmosphere * haze * day;   // light scattered by the air
        c += lift * (base + vec3(0.02, 0.04, 0.08)) * (1.0 - day);        // only while a map overlay is shown
        if (hasNight > 0.5) {
          vec3 lights = texture2D(night, vUv).rgb;
          c += max(lights - vec3(0.02, 0.02, 0.06), 0.0) * 1.3 * smoothstep(0.08, -0.12, mu);
        }
        float rim = pow(1.0 - max(dot(normalize(vN), normalize(cameraPosition - vW)), 0.0), 3.0);
        c += atmosphere * rim * smoothstep(-0.2, 0.4, mu);
        gl_FragColor = vec4(c, 1.0);
        #include <colorspace_fragment>
      }`,
  });
}

function sunMaterial() {
  return new THREE.ShaderMaterial({
    uniforms: { colour: { value: new THREE.Color("#fff1c9") } },
    vertexShader: LOG_V + `
      varying vec3 vN; varying vec3 vW;
      void main() {
        vN = normalize(mat3(modelMatrix) * normal);
        vec4 w = modelMatrix * vec4(position, 1.0); vW = w.xyz;
        gl_Position = projectionMatrix * viewMatrix * w;
        #include <logdepthbuf_vertex>
      }`,
    fragmentShader: LOG_F + `
      uniform vec3 colour; varying vec3 vN; varying vec3 vW;
      void main() {
        #include <logdepthbuf_fragment>
        float mu = max(dot(normalize(vN), normalize(cameraPosition - vW)), 0.0);
        gl_FragColor = vec4(colour * (1.0 - 0.6 * (1.0 - mu)), 1.0);   // limb darkening, u = 0.6
        #include <colorspace_fragment>
      }`,
  });
}

function pointsMaterial() {
  return new THREE.ShaderMaterial({
    uniforms: { scale: { value: 1 } },
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    vertexShader: LOG_V + `
      attribute float size; attribute vec3 tint; varying vec3 vC; uniform float scale;
      void main() {
        vC = tint;
        gl_PointSize = size * scale;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        #include <logdepthbuf_vertex>
      }`,
    fragmentShader: LOG_F + `
      varying vec3 vC;
      void main() {
        #include <logdepthbuf_fragment>
        float r = length(gl_PointCoord - 0.5) * 2.0;
        if (r > 1.0) discard;
        gl_FragColor = vec4(vC, smoothstep(1.0, 0.35, r));
        #include <colorspace_fragment>
      }`,
  });
}

// -------------------------------------------------------------------- shapes
function globe(segments = 128) {
  // unit sphere in body-fixed axes: x to longitude 0, z to the north pole;
  // u = 0 at longitude -180, v = 1 at the north pole (matches the maps)
  const rows = segments / 2, pos = [], uv = [], index = [];
  for (let i = 0; i <= rows; i++) {
    const lat = (i / rows - 0.5) * Math.PI;
    for (let j = 0; j <= segments; j++) {
      const lon = (j / segments - 0.5) * 2 * Math.PI;
      pos.push(Math.cos(lat) * Math.cos(lon), Math.cos(lat) * Math.sin(lon), Math.sin(lat));
      uv.push(j / segments, i / rows);
    }
  }
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < segments; j++) {
      const a = i * (segments + 1) + j, b = a + segments + 1;
      index.push(a, a + 1, b, b, a + 1, b + 1);
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute("normal", new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
  g.setIndex(index);
  return g;
}

// Saturn's rings from their measured radii (km); alpha follows optical depth.
const RINGS = [[66900, 74510, 0.08, "#8c7f6c"], [74658, 92000, 0.3, "#9d8e76"], [92000, 117580, 0.92, "#dccaa6"],
  [117580, 122170, 0.12, "#8a7d6a"], [122170, 133420, 0.7, "#cbb896"], [133750, 136775, 0.65, "#c4b291"],
  [139900, 140500, 0.35, "#b9aa90"]];

function ringTexture(inner, outer) {
  const n = 2048, canvas = document.createElement("canvas");
  canvas.width = n; canvas.height = 2;
  const ctx = canvas.getContext("2d");
  for (let x = 0; x < n; x++) {
    const r = inner + (x + 0.5) / n * (outer - inner);
    const ring = RINGS.find(v => r >= v[0] && r < v[1]);
    if (!ring) continue;
    ctx.globalAlpha = ring[2];
    ctx.fillStyle = ring[3];
    ctx.fillRect(x, 0, 1, 2);
  }
  const t = new THREE.CanvasTexture(canvas);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

function ringMesh(inner, outer, tex, planetRadius) {
  const g = new THREE.RingGeometry(inner, outer, 256, 1);
  const m = new THREE.ShaderMaterial({
    uniforms: { map: { value: tex }, sunDir: { value: new THREE.Vector3(1, 0, 0) }, centre: { value: new THREE.Vector3() },
      radius: { value: planetRadius }, inner: { value: inner }, outer: { value: outer } },
    transparent: true, side: THREE.DoubleSide, depthWrite: false,
    vertexShader: LOG_V + `
      varying vec3 vW; varying float vR; uniform float inner, outer;
      void main() {
        vR = (length(position.xy) - inner) / (outer - inner);
        vec4 w = modelMatrix * vec4(position, 1.0); vW = w.xyz;
        gl_Position = projectionMatrix * viewMatrix * w;
        #include <logdepthbuf_vertex>
      }`,
    fragmentShader: LOG_F + `
      uniform sampler2D map; uniform vec3 sunDir, centre; uniform float radius; varying vec3 vW; varying float vR;
      void main() {
        #include <logdepthbuf_fragment>
        vec4 c = texture2D(map, vec2(vR, 0.5));
        vec3 o = vW - centre;
        float b = dot(o, sunDir);
        float shadow = (b < 0.0 && dot(o, o) - b * b < radius * radius) ? 0.12 : 1.0;
        gl_FragColor = vec4(c.rgb * shadow, c.a);
        #include <colorspace_fragment>
      }`,
  });
  return new THREE.Mesh(g, m);
}

export function colourFromTeff(t) {
  if (!t) return new THREE.Color("#cfd6e6");
  // blackbody colour (Tanner Helland's fit), for display only
  const k = clamp(t, 1500, 30000) / 100;
  const r = k <= 66 ? 255 : 329.7 * Math.pow(k - 60, -0.1332);
  const g = k <= 66 ? 99.47 * Math.log(k) - 161.1 : 288.1 * Math.pow(k - 60, -0.0755);
  const b = k >= 66 ? 255 : k <= 19 ? 0 : 138.5 * Math.log(k - 10) - 305.0;
  return new THREE.Color().setRGB(clamp(r, 0, 255) / 255, clamp(g, 0, 255) / 255, clamp(b, 0, 255) / 255, THREE.SRGBColorSpace);
}

function teffFromBV(bv) {
  return 4600 * (1 / (0.92 * bv + 1.7) + 1 / (0.92 * bv + 0.62));
}

// --------------------------------------------------------------------- view
export class View {
  constructor(canvas, labelLayer, onSelect) {
    this.canvas = canvas;
    this.labelLayer = labelLayer;
    this.onSelect = onSelect;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, logarithmicDepthBuffer: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.camera = new THREE.PerspectiveCamera(45, 1, 0.001, 1e17);
    this.camera.up.set(0, 0, 1);
    this.textures = new THREE.TextureLoader();
    this.mode = "solar";
    this.options = { orbits: true, labels: true, enlarge: false };
    this.pending = 0;             // requests for positions still on their way
    this.cam = { solar: { az: -1.9, el: 0.75, dist: 5.5 * AU }, stars: { az: -1.9, el: 0.55, dist: 18 },
      system: { az: -Math.PI / 2, el: 1.2, dist: 2e7 } };
    this.focus = "planet:10";
    this.selected = "planet:10";
    this.t = 0;
    this.bodies = new Map();        // id -> {mesh, info, kind}
    this.extra = new Map();         // id -> path data for small bodies, moons, spacecraft
    this.solar = null;
    this.labels = new Map();
    this.sphere = globe();
    this.scenes = { solar: new THREE.Scene(), stars: new THREE.Scene(), system: new THREE.Scene() };
    this.sky = null;
    this.orbitLines = new Map();
    this.transition = null;
    this._bind();
  }

  // ------------------------------------------------------------- input
  _bind() {
    const pointers = new Map();
    let last = null, moved = 0;
    const c = this.canvas;
    c.addEventListener("pointerdown", e => { c.setPointerCapture(e.pointerId); pointers.set(e.pointerId, [e.clientX, e.clientY]); moved = 0; last = null; });
    c.addEventListener("pointermove", e => {
      if (!pointers.has(e.pointerId)) return;
      const prev = pointers.get(e.pointerId);
      pointers.set(e.pointerId, [e.clientX, e.clientY]);
      const cam = this.cam[this.mode];
      if (pointers.size === 1) {
        const dx = e.clientX - prev[0], dy = e.clientY - prev[1];
        moved += Math.abs(dx) + Math.abs(dy);
        cam.az -= dx * 0.005;
        cam.el = clamp(cam.el + dy * 0.005, -1.55, 1.55);
      } else {
        const [a, b] = [...pointers.values()];
        const d = Math.hypot(a[0] - b[0], a[1] - b[1]);
        if (last) this.zoom(last / d);
        last = d;
      }
    });
    const up = e => { pointers.delete(e.pointerId); last = null; };
    c.addEventListener("pointerup", up);
    c.addEventListener("pointercancel", up);
    c.addEventListener("wheel", e => { e.preventDefault(); this.zoom(Math.exp(clamp(e.deltaY, -300, 300) * 0.0016)); }, { passive: false });
  }

  zoom(factor) {
    const cam = this.cam[this.mode];
    const radius = this.mode === "solar" ? this.drawRadius(this.focus) || 0.05 : this.mode === "system" ? this.systemStarRadius : 0.01;
    const [lo, hi] = this.mode === "stars" ? [0.05, 2000] : [radius * 1.25, this.mode === "solar" ? 4000 * AU : 500 * AU];
    cam.dist = clamp(cam.dist * factor, lo, hi);
  }

  // ------------------------------------------------------------- set-up
  setSceneData(scene) {
    this.constants = scene;
    for (const [id, info] of Object.entries(scene.bodies)) this.addMajor(id, info);
  }

  addMajor(id, info) {
    if (this.bodies.has(id)) return;
    let mesh;
    if (id === "planet:10") {
      mesh = new THREE.Mesh(this.sphere, sunMaterial());
      const glow = new THREE.Sprite(new THREE.SpriteMaterial({ map: this._glow(), blending: THREE.AdditiveBlending, depthWrite: false, transparent: true }));
      this.glow = glow;
      this.scenes.solar.add(glow);
    } else {
      mesh = new THREE.Mesh(this.sphere, planetMaterial({ color: info.color,
        atmosphere: id === "planet:399" ? "#35679f" : id === "planet:299" ? "#8a7a4a" : "#000000",
        haze: id === "planet:399" ? 0.2 : 0 }));
    }
    mesh.matrixAutoUpdate = false;
    mesh.visible = false;
    this.scenes.solar.add(mesh);
    const entry = { mesh, info, id };
    if (id === "planet:699") {
      const tex = ringTexture(66900, 140500);
      entry.ring = ringMesh(66900, 140500, tex, info.radii[0]);
      entry.ring.matrixAutoUpdate = false;
      this.scenes.solar.add(entry.ring);
      mesh.material.uniforms.ringMap.value = tex;
      mesh.material.uniforms.ringInner.value = 66900;
      mesh.material.uniforms.ringOuter.value = 140500;
    }
    this.bodies.set(id, entry);
  }

  _glow() {
    const c = document.createElement("canvas");
    c.width = c.height = 128;
    const g = c.getContext("2d"), r = g.createRadialGradient(64, 64, 2, 64, 64, 62);
    r.addColorStop(0, "rgba(255,240,200,1)"); r.addColorStop(0.18, "rgba(255,210,120,0.45)"); r.addColorStop(1, "rgba(255,180,80,0)");
    g.fillStyle = r; g.fillRect(0, 0, 128, 128);
    const t = new THREE.CanvasTexture(c);
    t.colorSpace = THREE.SRGBColorSpace;
    return t;
  }

  _loadTexture(entry) {
    const key = entry.info.texture;
    if (!key || entry.textureRequested) return;
    entry.textureRequested = true;
    const set = (uniform, flag, name) => this.textures.load(`textures/${name}.jpg`, tex => {
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.anisotropy = 8;
      entry.mesh.material.uniforms[uniform].value = tex;
      entry.mesh.material.uniforms[flag].value = 1;
    });
    set("map", "hasMap", key);
    if (key === "earth") set("night", "hasNight", "night");
  }

  setSolar(data) {
    this.solar = data;
    for (const [id, pts] of Object.entries(data.orbits)) {
      this._orbitLine(id, pts, data.bodies[id] ? this.constants.bodies[id].color : "#666666");
    }
  }

  _orbitLine(id, points, colour) {
    let line = this.orbitLines.get(id);
    if (!line || line.capacity < points.length + 2) {
      if (line) { this.scenes.solar.remove(line.object); line.object.geometry.dispose(); }
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(new Float32Array((points.length + 2) * 3), 3));
      const object = new THREE.Line(g, new THREE.LineBasicMaterial({ color: colour, transparent: true, opacity: 0.45 }));
      object.frustumCulled = false;
      this.scenes.solar.add(object);
      line = { object, capacity: points.length + 2 };
      this.orbitLines.set(id, line);
    }
    line.points = points;
  }

  setPath(id, path, info) {
    this.extra.set(id, { path, info });
    if (!this.bodies.has(id)) {
      const isMoon = id.startsWith("moon:");
      if (isMoon && this.constants.bodies[id]) this.addMajor(id, this.constants.bodies[id]);
      else {
        const colour = id.startsWith("sc:") ? "#9ff0c8" : info.kind === "comet" ? "#9fe3ff" : "#c9b8a2";
        const mesh = new THREE.Mesh(this.sphere, planetMaterial({ color: info.radii ? "#8f857a" : colour }));
        mesh.matrixAutoUpdate = false;
        mesh.visible = false;
        this.scenes.solar.add(mesh);
        this.bodies.set(id, { mesh, id, info: { name: info.name, radii: info.radii, color: colour } });
      }
    }
    const entry = this.bodies.get(id);
    this._orbitLine(id, path.orbit.p, entry.info.color || "#9fb4d8");
  }

  setShape(id, shape, radiusKm) {
    const entry = this.bodies.get(id);
    if (!entry) return;
    const g = new THREE.BufferGeometry();
    const flat = [];
    for (let i = 0; i < shape.faces.length; i++) {
      const k = 3 * shape.faces[i];
      flat.push(shape.vertices[k], shape.vertices[k + 1], shape.vertices[k + 2]);
    }
    g.setAttribute("position", new THREE.Float32BufferAttribute(flat, 3));
    g.setAttribute("uv", new THREE.Float32BufferAttribute(new Float32Array(flat.length / 3 * 2), 2));
    g.computeVertexNormals();
    entry.mesh.geometry = g;
    entry.hasShape = true;
    entry.info.radii = [radiusKm, radiusKm, radiusKm];
  }

  remove(id) {
    const entry = this.bodies.get(id);
    this.extra.delete(id);
    if (entry && !this.constants.bodies[id]) { this.scenes.solar.remove(entry.mesh); this.bodies.delete(id); }
    else if (entry) entry.mesh.visible = false;
    const line = this.orbitLines.get(id);
    if (line) { this.scenes.solar.remove(line.object); this.orbitLines.delete(id); }
    this._dropLabel(id);
  }

  // -------------------------------------------------------- shadow paths
  // Lines of [lon, lat] drawn on the Earth, fixed to its surface. While shown,
  // the night side is lightened so the geography can be read.
  setGroundTrack(track) {
    const earth = this.bodies.get("planet:399");
    if (this.ground) {
      this.ground.group.traverse(o => { o.geometry?.dispose(); o.material?.dispose(); });
      earth?.mesh.remove(this.ground.group);
      this.ground = null;
    }
    if (earth) earth.mesh.material.uniforms.lift.value = track ? 0.45 : 0;
    if (!track || !earth) return;
    const group = new THREE.Group();
    const flattening = 1 / 298.257223563;
    const onGlobe = ([lon, lat], up) => {             // geodetic degrees -> the unit globe, just above ground
      const beta = Math.atan((1 - flattening) * Math.tan(lat * DEG));
      return new THREE.Vector3(Math.cos(beta) * Math.cos(lon * DEG), Math.cos(beta) * Math.sin(lon * DEG), Math.sin(beta)).multiplyScalar(up);
    };
    // tubes, not GL lines, so they stay visible on dense screens: [colour, opacity, radius in Earth radii]
    const style = { centre: ["#ffb21f", 1, 0.0024], limit_a: ["#ffe29a", 0.9, 0.0016], limit_b: ["#ffe29a", 0.9, 0.0016],
      sigma_a: ["#ff6f61", 0.55, 0.0011], sigma_b: ["#ff6f61", 0.55, 0.0011] };
    for (const [name, points] of Object.entries(track.lines)) {
      const [color, opacity, radius] = style[name] || ["#ffffff", 0.7, 0.0012];
      const spine = points.map(p => onGlobe(p, 1.003)).filter((p, i, all) => !i || p.distanceTo(all[i - 1]) > 1e-6);
      if (spine.length < 2) continue;
      const g = new THREE.TubeGeometry(new THREE.CatmullRomCurve3(spine), spine.length * 2, radius, 5);
      group.add(new THREE.Mesh(g, new THREE.MeshBasicMaterial({ color, transparent: true, opacity })));
    }
    if (track.site) {
      const dot = new THREE.Mesh(new THREE.SphereGeometry(0.011, 16, 10), new THREE.MeshBasicMaterial({ color: "#4fd6ff" }));
      dot.position.copy(onGlobe(track.site, 1.004));
      group.add(dot);
    }
    earth.mesh.add(group);
    this.ground = { group, t: track.t };
  }

  // turn the camera so that a place on the focused Earth faces it at time t
  lookAtPlace(lon, lat, t) {
    const earth = this.bodies.get("planet:399");
    if (!earth) return;
    const { rot } = this.matrixFor(earth, [0, 0, 0], t);
    const v = new THREE.Vector3(Math.cos(lat * DEG) * Math.cos(lon * DEG), Math.cos(lat * DEG) * Math.sin(lon * DEG), Math.sin(lat * DEG)).applyMatrix4(rot);
    this.cam.solar.az = Math.atan2(v.y, v.x);
    this.cam.solar.el = clamp(Math.asin(clamp(v.z, -1, 1)), -1.5, 1.5);
  }

  // ---------------------------------------------------- an unconfirmed object
  // `swarm`: the places it could be at one moment (km, heliocentric ecliptic),
  // some of the orbits it could be on, and which of each would hit the Earth.
  setSwarm(swarm) {
    if (this.swarm) {
      this.swarm.group.traverse(o => { o.geometry?.dispose(); o.material?.dispose(); });
      this.scenes.solar.remove(this.swarm.group);
      this.swarm = null;
    }
    if (!swarm) return;
    const base = swarm.nominal, group = new THREE.Group();   // small numbers for the graphics card
    const local = p => [p[0] - base[0], p[1] - base[1], p[2] - base[2]];
    const n = swarm.cloud.p.length + 1;
    const pos = new Float32Array(n * 3), size = new Float32Array(n), tint = new Float32Array(n * 3);
    const paint = (i, p, px, colour) => {
      pos.set(local(p), i * 3);
      size[i] = px * Math.min(window.devicePixelRatio, 2);
      const c = new THREE.Color(colour);
      tint.set([c.r, c.g, c.b], i * 3);
    };
    swarm.cloud.p.forEach((p, i) => paint(i, p, swarm.cloud.impact[i] ? 6 : 2.6, swarm.cloud.impact[i] ? "#ff4d4d" : "#8fd3ff"));
    paint(n - 1, base, 9, "#ffffff");
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    g.setAttribute("size", new THREE.BufferAttribute(size, 1));
    g.setAttribute("tint", new THREE.BufferAttribute(tint, 3));
    const points = new THREE.Points(g, pointsMaterial());
    points.frustumCulled = false;
    group.add(points);
    const orbits = new THREE.Group();
    swarm.orbits.forEach((line, i) => {
      const hits = swarm.orbit_impact[i];
      const lg = new THREE.BufferGeometry().setFromPoints(line.map(p => new THREE.Vector3(...local(p))));
      const object = new THREE.Line(lg, new THREE.LineBasicMaterial({ color: hits ? "#ff6f61" : "#5f86b8", transparent: true, opacity: hits ? 0.6 : 0.2, depthWrite: false }));
      object.frustumCulled = false;
      orbits.add(object);
    });
    group.add(orbits);
    this.scenes.solar.add(group);
    this.swarm = { group, points, orbits, base, t: swarm.t, name: swarm.name };
  }

  _placeSwarm(t, origin) {
    const s = this.swarm;
    if (!s) return;
    s.group.position.set(s.base[0] - origin[0], s.base[1] - origin[1], s.base[2] - origin[2]);
    s.points.visible = Math.abs(t - s.t) < 0.5;        // the cloud is for one moment
    s.orbits.visible = this.options.orbits;
    const xy = s.points.visible && this.options.labels && this._project([s.group.position.x, s.group.position.y, s.group.position.z]);
    if (xy) this._label("label:swarm", `${s.name} (middle estimate)`, "#ffffff", xy[0], xy[1], { plain: false });
  }

  // ------------------------------------------------------------- positions
  position(id, t = this.t) {
    // heliocentric km, or null when the data do not cover t
    if (id === "planet:10") return [0, 0, 0];
    if (this.solar?.bodies[id]) return sample(this.solar.bodies[id], t);
    const e = this.extra.get(id);
    if (!e) return null;
    const limits = e.path.coverage;               // a spacecraft outside JPL's trajectory is not drawn
    if (limits && (t < limits[0] || t > limits[1])) return null;
    const rel = sample(e.path.fine, t) || sample(e.path.orbit, t) || this._periodic(e.path, t);
    if (!rel) return null;
    if (e.path.center === "planet:10") return rel;
    const centre = this.position(e.path.center, t);
    return centre && [rel[0] + centre[0], rel[1] + centre[1], rel[2] + centre[2]];
  }

  _periodic(path, t) {
    // a moon outside the fetched window: repeat its last full orbit
    if (!path.period_d || path.center === "planet:10") return null;
    const a = path.orbit.t[0], p = path.period_d;
    return sample(path.orbit, a + ((((t - a) % p) + p) % p));
  }

  // the selected object's track as seen from the planet in view (an encounter)
  _flyby(t, origin) {
    const id = this.selected, e = this.extra.get(id), focus = this.focus;
    if (this.flyby) this.flyby.visible = false;
    if (!this.options.orbits || !e || e.path.center !== "planet:10" || !this.solar?.bodies[focus]) return;
    const relative = tt => {
      const a = this.position(id, tt), b = this.position(focus, tt);
      return a && b && [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    };
    const now = relative(t), next = relative(t + 0.01), centre = this.position(focus, t);
    if (!now || !next || Math.hypot(...now) > 5e6) return;
    const speed = Math.hypot(next[0] - now[0], next[1] - now[1], next[2] - now[2]) / 0.01;      // km per day
    const half = clamp(6 * Math.max(Math.hypot(...now), this.cam.solar.dist) / Math.max(speed, 1), 0.2, 12);
    // even steps, plus the finer samples the trajectory carries around the encounter
    const times = Array.from({ length: 301 }, (_, i) => t - half + i / 150 * half);
    for (const x of e.path.fine.t) if (x > t - half && x < t + half) times.push(x);
    times.sort((a, b) => a - b);
    if (!this.flyby) {
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(3 * 4000), 3));
      this.flyby = new THREE.Line(g, new THREE.LineBasicMaterial({ color: "#f0b44c" }));
      this.flyby.frustumCulled = false;
      this.scenes.solar.add(this.flyby);
    }
    const buf = this.flyby.geometry.attributes.position.array;
    let n = 0;
    for (const x of times) {
      const r = n < 4000 && relative(x);
      if (!r) continue;
      for (let k = 0; k < 3; k++) buf[3 * n + k] = r[k] + centre[k] - origin[k];
      n++;
    }
    this.flyby.geometry.setDrawRange(0, n);
    this.flyby.geometry.attributes.position.needsUpdate = true;
    this.flyby.visible = n > 1;
  }

  drawRadius(id) {
    const e = this.bodies.get(id);
    const r = e?.info.radii?.[0] || 0;
    if (!this.options.enlarge) return r;
    // the planet system being looked at stays at true size, or its moons would be inside it
    const system = k => this.constants?.bodies[k]?.parent || this.extra.get(k)?.path.center || k;
    if (this.focus !== "planet:10" && system(id) === system(this.focus)) return r;
    return r * (id === "planet:10" ? 20 : id.startsWith("moon:") ? 1 : 800);
  }

  matrixFor(entry, rel, t) {
    const scale = this.options.enlarge ? this.drawRadius(entry.id) / (entry.info.radii?.[0] || 1) : 1;
    const radii = (entry.info.radii || [0, 0, 0]).map(r => r * scale);
    const m = new THREE.Matrix4().makeTranslation(rel[0], rel[1], rel[2]);
    const spin = entry.info.spin;
    const rot = new THREE.Matrix4();
    if (spin) {
      const T = t / 36525;
      let ra = spin.ra[0] + spin.ra[1] * T + spin.ra[2] * T * T;
      let dec = spin.dec[0] + spin.dec[1] * T + spin.dec[2] * T * T;
      let w = spin.pm[0] + ((spin.pm[1] * t) % 360) + spin.pm[2] * t * t;
      (spin.angles || []).forEach((poly, i) => {
        const E = (poly[0] + poly[1] * T + (poly[2] || 0) * T * T) * DEG;
        ra += (spin.nra[i] || 0) * Math.sin(E);
        dec += (spin.ndec[i] || 0) * Math.cos(E);
        w += (spin.npm[i] || 0) * Math.sin(E);
      });
      rot.makeRotationX(-this.constants.obliquity_rad)
        .multiply(new THREE.Matrix4().makeRotationZ((90 + ra) * DEG))
        .multiply(new THREE.Matrix4().makeRotationX((90 - dec) * DEG))
        .multiply(new THREE.Matrix4().makeRotationZ(w * DEG));
    }
    m.multiply(rot);
    m.multiply(new THREE.Matrix4().makeScale(radii[0], radii[1] ?? radii[0], radii[2]));
    return { m, rot, radius: radii[0] };
  }

  // ------------------------------------------------------------- focusing
  setFocus(id, { distance, above } = {}) {
    const from = this.position(this.focus) || this.origin || [0, 0, 0];
    this.focus = id;
    this.selected = id;
    this.transition = { from, start: performance.now() };
    const r = this.drawRadius(id);
    const here = this.position(id);
    if (here && id !== "planet:10") {                // look from the sunlit side
      this.cam.solar.az = Math.atan2(-here[1], -here[0]) + 0.75;
      this.cam.solar.el = 0.35;
    }
    if (above) this.cam.solar.el = 1.25;
    // something with no size (a spacecraft) is shown from far enough to see where it is
    const about = this.extra.get(id)?.path.center;
    const centre = about && about !== "planet:10" ? this.position(about) : null;
    const reach = here ? (centre ? 3.5 * Math.hypot(here[0] - centre[0], here[1] - centre[1], here[2] - centre[2])
      : Math.max(2.8 * Math.hypot(...here), 0.05 * AU)) : AU;
    const narrow = Math.max(1, 0.85 * (this.canvas.clientHeight || 1) / (this.canvas.clientWidth || 1));    // phones held upright
    this.cam.solar.dist = (distance || (id === "planet:10" ? 5.5 * AU : r ? r * 4.2 : reach)) * narrow;
  }

  // ------------------------------------------------------------- star sky
  setSky(sky) {
    this.skyData = sky;
    const n = sky.stars.length, pos = new Float32Array(n * 3), size = new Float32Array(n), tint = new Float32Array(n * 3);
    sky.stars.forEach((s, i) => {
      pos.set([s[0], s[1], s[2]], i * 3);
      const m = s[3];
      size[i] = clamp(5.4 - 0.72 * m, 1.1, 7);
      const c = colourFromTeff(teffFromBV(s[4])), b = clamp(1.1 - 0.13 * m, 0.22, 1);
      tint.set([c.r * b, c.g * b, c.b * b], i * 3);
    });
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    g.setAttribute("size", new THREE.BufferAttribute(size, 1));
    g.setAttribute("tint", new THREE.BufferAttribute(tint, 3));
    const points = new THREE.Points(g, pointsMaterial());
    points.frustumCulled = false;
    this.sky = points;
    this.scenes.solar.add(points);
    this.skySystem = new THREE.Points(g, points.material);
    this.skySystem.frustumCulled = false;
  }

  // ------------------------------------------------------------ neighbourhood
  setNeighbourhood(data) {
    const scene = this.scenes.stars;
    scene.clear();
    this.neighbours = data.stars;
    const n = data.stars.length, pos = new Float32Array(n * 3), size = new Float32Array(n), tint = new Float32Array(n * 3);
    data.stars.forEach((s, i) => {
      pos.set(s.p, i * 3);
      size[i] = clamp(9 - 0.55 * (s.absmag ?? 14), 2.2, 11);
      const c = colourFromTeff(s.teff);
      tint.set([c.r, c.g, c.b], i * 3);
    });
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    g.setAttribute("size", new THREE.BufferAttribute(size, 1));
    g.setAttribute("tint", new THREE.BufferAttribute(tint, 3));
    const points = new THREE.Points(g, pointsMaterial());
    points.frustumCulled = false;
    scene.add(points);
    const sun = new THREE.Mesh(new THREE.SphereGeometry(0.06, 24, 16), new THREE.MeshBasicMaterial({ color: "#ffe08a" }));
    scene.add(sun);
    for (let r = 5; r <= data.radius_pc; r += 5) scene.add(this._circle(r, "#2c3a63"));
    this.named = data.stars.filter(s => !/^(HIP|Gaia)/.test(s.name)).sort((a, b) => (a.mag ?? 99) - (b.mag ?? 99));
  }

  setStarMarker(info) {
    this.starMarker = info;       // {id, name, position_pc}
    const [x, y] = info.position_pc, d = Math.hypot(...info.position_pc);
    const narrow = Math.max(1, 0.85 * (this.canvas.clientHeight || 1) / (this.canvas.clientWidth || 1));
    this.cam.stars.az = Math.atan2(y, x) + Math.PI / 2;        // the star to the left of the Sun, clear of the panel
    this.cam.stars.el = 0.45;
    this.cam.stars.dist = clamp(d * 3.6, 4, 900) * narrow;
  }

  _circle(radius, colour, segments = 180) {
    const pts = [];
    for (let i = 0; i <= segments; i++) pts.push(new THREE.Vector3(radius * Math.cos(i / segments * 2 * Math.PI), radius * Math.sin(i / segments * 2 * Math.PI), 0));
    return new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: colour }));
  }

  // --------------------------------------------------------- exoplanet system
  setSystem(info) {
    const scene = this.scenes.system, r = info.render;
    scene.clear();
    this.system = info;
    this.systemStarRadius = (r.star_radius_sun || 1) * 695700;
    const star = new THREE.Mesh(new THREE.SphereGeometry(this.systemStarRadius, 64, 32), sunMaterial());
    star.material.uniforms.colour.value = colourFromTeff(r.teff);
    scene.add(star);
    const orbits = r.planets.filter(p => p.a_au);
    this.systemPlanets = orbits.map(p => {
      const a = p.a_au * AU, e = clamp(p.e || 0, 0, 0.95), pts = [];
      for (let i = 0; i <= 360; i++) {
        const E = i / 360 * 2 * Math.PI;
        pts.push(new THREE.Vector3(a * (Math.cos(E) - e), a * Math.sqrt(1 - e * e) * Math.sin(E), 0));
      }
      // the argument of periastron (of the star's orbit) is turned by 180 deg for the planet
      const turn = p.peri_arg != null ? (p.peri_arg + 180) * DEG : 0;
      const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: "#5b6c99" }));
      line.rotation.z = turn;
      scene.add(line);
      const radius = (p.radius_earth || 1) * 6378.137;
      const mesh = new THREE.Mesh(this.sphere, planetMaterial({ color: p.radius_earth > 6 ? "#c9a27c" : p.radius_earth > 2 ? "#8fc3d6" : "#b7a08a" }));
      scene.add(mesh);
      return { ...p, mesh, a, e, turn, radius };
    });
    if (r.habitable) {
      const ring = new THREE.Mesh(new THREE.RingGeometry(r.habitable.inner * AU, r.habitable.outer * AU, 180),
        new THREE.MeshBasicMaterial({ color: "#3fa873", transparent: true, opacity: 0.16, side: THREE.DoubleSide, depthWrite: false }));
      scene.add(ring);
    }
    if (this.skySystem) scene.add(this.skySystem);
    const outer = Math.max(...orbits.map(p => p.a_au), 0.02) * AU;
    this.cam.system.dist = outer * 3.7;
  }

  systemPosition(p, t) {
    // anomaly zero at transit (planet on the observer's side, drawn towards -y)
    const jd = t + 2451545.0;
    let M = 0;
    if (p.period_d) {
      const e = p.e, towards = -Math.PI / 2 - p.turn;
      const nu0 = p.tran_t ? towards : 0;
      const E0 = 2 * Math.atan2(Math.sqrt(1 - e) * Math.sin(nu0 / 2), Math.sqrt(1 + e) * Math.cos(nu0 / 2));
      const M0 = E0 - e * Math.sin(E0);
      M = M0 + 2 * Math.PI * ((jd - (p.tran_t || 2451545.0)) / p.period_d);
    }
    let E = M % (2 * Math.PI);
    for (let i = 0; i < 30; i++) E -= (E - p.e * Math.sin(E) - M % (2 * Math.PI)) / (1 - p.e * Math.cos(E));
    const x = p.a * (Math.cos(E) - p.e), y = p.a * Math.sqrt(1 - p.e * p.e) * Math.sin(E);
    const c = Math.cos(p.turn), s = Math.sin(p.turn);
    return [c * x - s * y, s * x + c * y, 0];
  }

  // ------------------------------------------------------------------ labels
  _label(id, text, colour, x, y, { selected = false, plain = false } = {}) {
    let l = this.labels.get(id);
    if (!l) {
      const el = document.createElement(plain ? "span" : "button");
      el.className = "label" + (plain ? " plain" : "");
      const dot = document.createElement("i"), span = document.createElement("span");
      el.append(dot, span);
      if (!plain) el.addEventListener("click", () => this.onSelect(el.dataset.id));
      this.labelLayer.append(el);
      l = { el, span, dot };
      this.labels.set(id, l);
    }
    l.el.dataset.id = id.replace(/^label:/, "");
    l.span.textContent = text;
    l.dot.style.background = colour;
    l.el.classList.toggle("selected", selected);
    l.el.style.transform = `translate(${Math.round(x + 4)}px, ${Math.round(y - 9)}px)`;
    l.used = true;
  }

  _dropLabel(id) {
    const l = this.labels.get(id);
    if (l) { l.el.remove(); this.labels.delete(id); }
  }

  _project(p) {
    const v = new THREE.Vector3(p[0], p[1], p[2]).project(this.camera);
    if (v.z > 1 || v.z < -1 || Math.abs(v.x) > 1.05 || Math.abs(v.y) > 1.05) return null;
    const x = (v.x + 1) / 2 * this.width, y = (1 - v.y) / 2 * this.height;
    return y < this.headerBottom + 6 ? null : [x, y];          // not under the search bar
  }

  // ------------------------------------------------------------------- frame
  render(t) {
    this.t = t;
    const w = this.canvas.clientWidth, h = this.canvas.clientHeight;
    if (w !== this.width || h !== this.height) {
      this.width = w; this.height = h;
      this.renderer.setSize(w, h, false);
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
      this.headerBottom = document.getElementById("top")?.getBoundingClientRect().bottom || 0;
    }
    // keep the focused body clear of the side panel
    const shift = w > 900 ? 206 : 0, lift = w > 900 ? 0 : h * 0.22;
    this.camera.setViewOffset(w, h, shift, lift, w, h);
    const cam = this.cam[this.mode];
    const dir = [Math.cos(cam.el) * Math.cos(cam.az), Math.cos(cam.el) * Math.sin(cam.az), Math.sin(cam.el)];
    this.camera.position.set(dir[0] * cam.dist, dir[1] * cam.dist, dir[2] * cam.dist);
    this.camera.near = Math.max(cam.dist * 1e-5, 1e-4);
    this.camera.updateProjectionMatrix();
    this.camera.lookAt(0, 0, 0);
    this.camera.updateMatrixWorld();
    for (const l of this.labels.values()) l.used = false;
    if (this.mode === "solar") { if (this._renderSolar(t) === false) return; }    // keep the last picture
    else if (this.mode === "stars") this._renderStars();
    else this._renderSystem(t);
    for (const [id, l] of this.labels) if (!l.used) this._dropLabel(id);
    this.renderer.render(this.scenes[this.mode], this.camera);
  }

  _renderSolar(t) {
    if (!this.solar || !this.constants) return;
    let origin = this.position(this.focus, t);
    if (!origin) {
      if (this.pending) return false;          // the data for this date are on their way
      // not covered on this date: look at its planet, or the Sun, from outside
      const about = this.extra.get(this.focus)?.path.center;
      const stand = about && this.position(about, t) ? about : "planet:10";
      origin = this.position(stand, t) || [0, 0, 0];
      const floor = 4 * this.drawRadius(stand);
      if (this.camera.position.length() < floor) {
        this.camera.position.setLength(floor);
        this.camera.near = floor * 1e-5;
        this.camera.updateProjectionMatrix();
        this.camera.updateMatrixWorld();
      }
    }
    if (this.transition) {
      const k = clamp((performance.now() - this.transition.start) / 700, 0, 1), s = k * k * (3 - 2 * k);
      origin = origin.map((v, i) => this.transition.from[i] + (v - this.transition.from[i]) * s);
      if (k >= 1) this.transition = null;
    }
    this.origin = origin;
    const camDist = this.cam.solar.dist;
    const pxPerRad = this.height / (2 * Math.tan(this.camera.fov * DEG / 2));
    if (this.sky) {
      this.sky.position.copy(this.camera.position);
      this.sky.scale.setScalar(SKY_KM);
    }
    const sunRel = [-origin[0], -origin[1], -origin[2]];
    const placed = [];
    for (const [id, entry] of this.bodies) {
      const isMoon = id.startsWith("moon:");
      const p = this.position(id, t);
      entry.mesh.visible = false;
      if (entry.ring) entry.ring.visible = false;
      if (!p) continue;
      const rel = [p[0] - origin[0], p[1] - origin[1], p[2] - origin[2]];
      const { m, rot, radius } = this.matrixFor(entry, rel, t);
      const distToCam = Math.hypot(rel[0] - this.camera.position.x, rel[1] - this.camera.position.y, rel[2] - this.camera.position.z);
      const pixels = radius / distToCam * pxPerRad;
      if (radius > 0 && pixels > 0.4) {
        entry.mesh.visible = true;
        entry.mesh.matrix.copy(m);
        entry.mesh.matrixWorldNeedsUpdate = true;
        if (pixels > 3) this._loadTexture(entry);
      }
      const sd = new THREE.Vector3(-p[0], -p[1], -p[2]).normalize();
      const u = entry.mesh.material.uniforms;
      if (u.sunDir) u.sunDir.value.copy(sd);
      if (entry.ring) {
        const centre = new THREE.Vector3(...rel);
        const scale = radius / entry.info.radii[0];
        entry.ring.visible = entry.mesh.visible;
        entry.ring.matrix.makeTranslation(...rel).multiply(rot).multiply(new THREE.Matrix4().makeScale(scale, scale, scale));
        entry.ring.matrixWorldNeedsUpdate = true;
        entry.ring.material.uniforms.sunDir.value.copy(sd);
        entry.ring.material.uniforms.centre.value.copy(centre);
        entry.ring.material.uniforms.radius.value = radius;
        u.centre.value.copy(centre);
        u.ringNormal.value.set(0, 0, 1).applyMatrix4(rot);
        u.ringInner.value = 66900 * scale;
        u.ringOuter.value = 140500 * scale;
      }
      // moons are labelled only when the view is close to their planet
      let show = true;
      if (isMoon) {
        const parent = this.position(this.constants.bodies[id]?.parent || this.extra.get(id)?.path.center, t);
        const sep = parent ? Math.hypot(p[0] - parent[0], p[1] - parent[1], p[2] - parent[2]) : 0;
        show = id === this.selected || sep / distToCam * pxPerRad > 24;
      }
      if (show) placed.push({ id, rel, name: entry.info.name, colour: entry.info.color, pixels });
    }
    if (this.glow) {
      this.glow.position.set(...sunRel);
      const d = this.camera.position.distanceTo(this.glow.position);
      this.glow.scale.setScalar(Math.max(696000 * (this.options.enlarge ? 20 : 1) * 7, d * 0.035));
    }
    this._flyby(t, origin);
    if (this.ground) this.ground.group.visible = Math.abs(t - this.ground.t) < 0.5;
    this._placeSwarm(t, origin);
    // orbit lines, drawn through the body's current position
    for (const [id, line] of this.orbitLines) {
      const path = this.extra.get(id)?.path, moon = path?.center, limits = path?.coverage;
      const aroundPlanet = moon && moon !== "planet:10";
      const opacity = aroundPlanet ? 0.35 : 0.45 * clamp(Math.log10(camDist / 1e6), 0, 1);
      line.object.visible = this.options.orbits && opacity > 0.01 && !(limits && (t < limits[0] || t > limits[1]));
      line.object.material.opacity = opacity;
      if (!line.object.visible) continue;
      const centre = aroundPlanet ? this.position(moon, t) : [0, 0, 0];
      if (!centre) { line.object.visible = false; continue; }
      const off = [centre[0] - origin[0], centre[1] - origin[1], centre[2] - origin[2]];
      const here = this.position(id, t);
      const relHere = here && [here[0] - centre[0], here[1] - centre[1], here[2] - centre[2]];
      const pts = line.points, buf = line.object.geometry.attributes.position.array;
      let nearest = -1, best = Infinity;
      if (relHere) {
        for (let i = 0; i < pts.length; i++) {
          const d = (pts[i][0] - relHere[0]) ** 2 + (pts[i][1] - relHere[1]) ** 2 + (pts[i][2] - relHere[2]) ** 2;
          if (d < best) { best = d; nearest = i; }
        }
        // only splice the point in when the body really is on this stretch of line
        const i = Math.min(nearest + 1, pts.length - 1), j = Math.max(nearest - 1, 0);
        const chord = Math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1], pts[i][2] - pts[j][2]);
        if (Math.sqrt(best) > chord) nearest = -1;
      }
      let n = 0;
      const push = q => { buf[n++] = q[0] + off[0]; buf[n++] = q[1] + off[1]; buf[n++] = q[2] + off[2]; };
      for (let i = 0; i < pts.length; i++) {
        if (i === nearest) push(relHere);      // replaces the nearest sample
        else push(pts[i]);
      }
      line.object.geometry.setDrawRange(0, n / 3);
      line.object.geometry.attributes.position.needsUpdate = true;
    }
    if (this.options.labels) {
      placed.sort((a, b) => (b.id === this.selected) - (a.id === this.selected) || (a.id > b.id ? 1 : -1));
      const taken = [];
      for (const b of placed) {
        if (b.pixels > this.height * 0.25) continue;
        const xy = this._project(b.rel);
        if (!xy) continue;
        if (b.id !== this.selected && taken.some(q => Math.abs(q[0] - xy[0]) < 48 && Math.abs(q[1] - xy[1]) < 13)) continue;
        taken.push(xy);
        this._label("label:" + b.id, b.name, b.colour || "#aab", xy[0], xy[1], { selected: b.id === this.selected });
      }
    }
  }

  _renderStars() {
    if (!this.neighbours || !this.options.labels) return;
    const taken = [];
    const put = (id, name, p, colour, selected, plain) => {
      const xy = this._project(p);
      if (!xy || (!selected && taken.some(q => Math.abs(q[0] - xy[0]) < 70 && Math.abs(q[1] - xy[1]) < 14))) return;
      taken.push(xy);
      this._label("label:" + id, name, colour, xy[0], xy[1], { selected, plain });
    };
    if (this.starMarker) put(this.starMarker.id, this.starMarker.name, this.starMarker.position_pc, "#ffffff", true);
    put("sun", "Sun", [0, 0, 0], "#ffe08a", false, true);
    for (const s of this.named.slice(0, 80)) if (s.id !== this.starMarker?.id) put(s.id, s.name, s.p, "#" + colourFromTeff(s.teff).getHexString(), false);
    for (let r = 5; r <= 25; r += 5) {
      const xy = this._project([0, -r, 0]);
      if (xy) this._label("label:ring" + r, `${r} pc`, "#56679b", xy[0], xy[1], { plain: true });
    }
  }

  _renderSystem(t) {
    if (!this.system) return;
    if (this.skySystem) {
      this.skySystem.position.copy(this.camera.position);
      this.skySystem.scale.setScalar(SKY_KM);
    }
    const pxPerRad = this.height / (2 * Math.tan(this.camera.fov * DEG / 2));
    const taken = [];
    for (const p of this.systemPlanets) {
      const pos = this.systemPosition(p, t);
      // true size unless that would be less than three pixels across
      const d = this.camera.position.distanceTo(new THREE.Vector3(...pos));
      const radius = Math.max(p.radius, 3 * d / pxPerRad);
      p.mesh.position.set(...pos);
      p.mesh.scale.setScalar(radius);
      p.mesh.material.uniforms.sunDir.value.set(-pos[0], -pos[1], -pos[2]).normalize();
      const xy = this.options.labels && this._project(pos);
      if (xy && !taken.some(q => Math.abs(q[0] - xy[0]) < 60 && Math.abs(q[1] - xy[1]) < 13)) {
        taken.push(xy);
        this._label("label:" + p.name, p.name, "#c9d3ee", xy[0], xy[1], { plain: true });
      }
    }
    const towards = this._project([0, -this.cam.system.dist * 0.22, 0]);
    if (towards) this._label("label:observer", "↓ towards Earth", "#7b88ad", towards[0], towards[1], { plain: true });
  }
}
