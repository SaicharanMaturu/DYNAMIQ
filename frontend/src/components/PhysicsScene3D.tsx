"use client";

import React, { useEffect, useRef, useState } from "react";
import * as THREE from "three";

export interface PhysicsScene3DProps {
  systemId: string;
  simulation: any;
  frameIndex: number;
  height?: number;
  highlightConcept?: string | null;
  comparisonSim?: any | null;
}

export function PhysicsScene3D({
  systemId,
  simulation,
  frameIndex,
  height = 360,
  highlightConcept = null,
  comparisonSim = null,
}: PhysicsScene3DProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [webglError, setWebglError] = useState<string | null>(null);

  const sceneRefs = useRef<{
    renderer?: THREE.WebGLRenderer;
    scene?: THREE.Scene;
    camera?: THREE.PerspectiveCamera;
    worldGroup?: THREE.Group;
    animId?: number;
  }>({});

  // Initialize Three.js WebGL stage once per mount
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    } catch {
      setWebglError("WebGL context unavailable in this browser; telemetry plots remain fully active.");
      return;
    }

    const w = el.clientWidth || 640;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(w, height);
    el.innerHTML = "";
    el.appendChild(renderer.domElement);

    const isLight = () => document.documentElement.dataset.theme === "daylight";
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(isLight() ? "#f4f4f5" : "#030304");

    const camera = new THREE.PerspectiveCamera(44, w / height, 0.1, 120);
    camera.position.set(0, 0.4, 8.2);
    camera.lookAt(0, 0, 0);

    const amb = new THREE.AmbientLight(0xf4f4f5, 0.8);
    scene.add(amb);
    const keyLight = new THREE.DirectionalLight(0xffffff, 1.15);
    keyLight.position.set(5, 8, 7);
    scene.add(keyLight);
    const rimLight = new THREE.DirectionalLight(0xe4e4e7, 0.5);
    rimLight.position.set(-6, -3, 4);
    scene.add(rimLight);

    const gridDark = new THREE.GridHelper(12, 24, 0x27272a, 0x121215);
    gridDark.rotation.x = Math.PI / 2;
    gridDark.position.z = -0.35;
    gridDark.visible = !isLight();
    scene.add(gridDark);

    const gridLight = new THREE.GridHelper(12, 24, 0xd4d4d8, 0xe4e4e7);
    gridLight.rotation.x = Math.PI / 2;
    gridLight.position.z = -0.35;
    gridLight.visible = isLight();
    scene.add(gridLight);

    const worldGroup = new THREE.Group();
    scene.add(worldGroup);

    sceneRefs.current = { renderer, scene, camera, worldGroup };

    const themeObserver = new MutationObserver(() => {
      const light = isLight();
      scene.background = new THREE.Color(light ? "#f4f4f5" : "#030304");
      gridDark.visible = !light;
      gridLight.visible = light;
    });
    themeObserver.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ["data-theme"],
    });

    const ro = new ResizeObserver(() => {
      if (!containerRef.current || !sceneRefs.current.renderer || !sceneRefs.current.camera) return;
      const nw = containerRef.current.clientWidth || 640;
      sceneRefs.current.camera.aspect = nw / height;
      sceneRefs.current.camera.updateProjectionMatrix();
      sceneRefs.current.renderer.setSize(nw, height);
    });
    ro.observe(el);

    return () => {
      themeObserver.disconnect();
      ro.disconnect();
      if (sceneRefs.current.animId) cancelAnimationFrame(sceneRefs.current.animId);
      renderer.dispose();
      sceneRefs.current = {};
    };
  }, [height]);

  // Synchronize 3D mechanical geometry directly with backend simulation states & concept highlights
  useEffect(() => {
    const { renderer, scene, camera, worldGroup } = sceneRefs.current;
    if (!renderer || !scene || !camera || !worldGroup || !simulation) return;

    while (worldGroup.children.length > 0) {
      const child = worldGroup.children[0];
      worldGroup.remove(child);
    }

    const timeArr: number[] = simulation.time || [];
    if (timeArr.length === 0) return;
    const idx = Math.max(0, Math.min(frameIndex, timeArr.length - 1));
    const st = simulation.states || {};
    const acc = simulation.accelerations || {};
    const cart = simulation.cartesian || {};
    const params = simulation.parameters || {};

    const isVelHi = highlightConcept === "velocity" || highlightConcept === "kinetic";
    const isAccHi = highlightConcept === "acceleration";
    const isEqHi = highlightConcept === "equilibrium" || highlightConcept === "angle" || highlightConcept === "position";
    const isPotHi = highlightConcept === "potential";

    const addLine = (pts: THREE.Vector3[], color: number, opacity = 1.0) => {
      if (pts.length < 2) return;
      const geo = new THREE.BufferGeometry().setFromPoints(pts);
      const mat = new THREE.LineBasicMaterial({ color, transparent: opacity < 1, opacity });
      worldGroup.add(new THREE.Line(geo, mat));
    };

    const addRod = (a: THREE.Vector3, b: THREE.Vector3, radius: number, color: number, opacity = 1.0) => {
      const dir = new THREE.Vector3().subVectors(b, a);
      const len = dir.length();
      if (len < 1e-4) return;
      const geo = new THREE.CylinderGeometry(radius, radius, len, 12);
      const mat = new THREE.MeshStandardMaterial({
        color,
        metalness: 0.35,
        roughness: 0.4,
        transparent: opacity < 1,
        opacity,
      });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.position.copy(a).addScaledVector(dir, 0.5);
      mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize());
      worldGroup.add(mesh);
    };

    const addSphere = (pos: THREE.Vector3, r: number, color: number, emissive = 0x000000, opacity = 1.0) => {
      const geo = new THREE.SphereGeometry(r, 24, 24);
      const mat = new THREE.MeshStandardMaterial({
        color,
        emissive,
        metalness: 0.25,
        roughness: 0.35,
        transparent: opacity < 1,
        opacity,
      });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.position.copy(pos);
      worldGroup.add(mesh);
      return mesh;
    };

    const addVectorArrow = (origin: THREE.Vector3, vec: THREE.Vector3, scaleFactor: number, color: number, highlighted = false) => {
      const len = vec.length() * scaleFactor;
      if (len < 0.04) return;
      const capped = Math.min(len, 2.2);
      const arrow = new THREE.ArrowHelper(
        vec.clone().normalize(),
        origin,
        capped,
        color,
        highlighted ? 0.26 : 0.18,
        highlighted ? 0.14 : 0.1
      );
      worldGroup.add(arrow);
    };

    camera.position.set(0, 0.2, 8.2);
    camera.lookAt(0, 0, 0);

    if (systemId === "projectile") {
      const xs: number[] = cart.x || st.x || [];
      const ys: number[] = cart.y || st.y || [];
      const maxSpan = Math.max(
        1,
        ...xs.map((v) => Math.abs(v)),
        ...ys.map((v) => Math.abs(v))
      );
      const sc = 5.2 / maxSpan;
      const cx = (xs[0] || 0) * sc - 2.6;
      const toVec = (x: number, y: number) => new THREE.Vector3(x * sc - cx - 2.6, y * sc - 1.7, 0);
      // Wait: center nicely around trajectory bounding box
      const minX = Math.min(...xs), maxX = Math.max(...xs);
      const minY = Math.min(0, ...ys), maxY = Math.max(1, ...ys);
      const fit = Math.min(6.4 / Math.max(maxX - minX, 1), 3.6 / Math.max(maxY - minY, 1));
      const midX = 0.5 * (minX + maxX);
      const mapPt = (x: number, y: number) => new THREE.Vector3((x - midX) * fit, (y - minY) * fit - 1.7, 0);

      // Ground baseline
      addLine([new THREE.Vector3(-4.2, (0 - minY) * fit - 1.7, 0), new THREE.Vector3(4.2, (0 - minY) * fit - 1.7, 0)], isEqHi ? 0x22d3ee : 0x334155);

      // Trajectory ribbon
      const trail = xs.slice(0, idx + 1).map((x, i) => mapPt(x, ys[i] || 0));
      addLine(trail, 0x38bdf8);

      const cur = mapPt(xs[idx] || 0, ys[idx] || 0);
      addSphere(cur, 0.19, isPotHi ? 0xa78bfa : isVelHi ? 0x34d399 : 0x22d3ee, isPotHi ? 0x4c1d95 : 0x083344);

      const vx = st.vx?.[idx] ?? 0;
      const vy = st.vy?.[idx] ?? 0;
      const ax = acc.vx_dot?.[idx] ?? 0;
      const ay = acc.vy_dot?.[idx] ?? -(params.g || 9.81);
      addVectorArrow(cur, new THREE.Vector3(vx, vy, 0), 0.12, isVelHi ? 0x34d399 : 0x10b981, isVelHi);
      addVectorArrow(cur, new THREE.Vector3(ax, ay, 0), 0.1, isAccHi ? 0xf43f5e : 0xa78bfa, isAccHi);

      if (comparisonSim?.states) {
        const cxs: number[] = comparisonSim.cartesian?.x || comparisonSim.states.x || [];
        const cys: number[] = comparisonSim.cartesian?.y || comparisonSim.states.y || [];
        const cIdx = Math.min(idx, cxs.length - 1);
        if (cIdx >= 0) {
          addLine(cxs.slice(0, cIdx + 1).map((x, i) => mapPt(x, cys[i] || 0)), 0xf472b6, 0.55);
          addSphere(mapPt(cxs[cIdx], cys[cIdx] || 0), 0.15, 0xf472b6, 0x000000, 0.65);
        }
      }
    } else if (systemId === "spring_mass" || systemId === "damped_spring_mass") {
      const xs: number[] = st.x || [];
      const maxAbs = Math.max(0.5, ...xs.map((v) => Math.abs(v)));
      const sc = Math.min(1.8, 2.2 / maxAbs);
      const wallX = -3.4;
      const eqX = 0.2;
      const curX = eqX + (xs[idx] || 0) * sc;

      // Wall & equilibrium reference
      addRod(new THREE.Vector3(wallX, -1.1, 0), new THREE.Vector3(wallX, 1.1, 0), 0.08, 0x475569);
      addLine([new THREE.Vector3(-4, -0.55, 0), new THREE.Vector3(4, -0.55, 0)], 0x1e293b);
      addLine([new THREE.Vector3(eqX, -1.2, 0), new THREE.Vector3(eqX, 1.2, 0)], isEqHi ? 0x22d3ee : 0x334155);

      // Helical spring segments
      const coils = 14;
      const springPts: THREE.Vector3[] = [];
      for (let k = 0; k <= coils; k++) {
        const frac = k / coils;
        const px = wallX + frac * Math.max(0.5, curX - wallX - 0.35);
        const py = k === 0 || k === coils ? 0 : (k % 2 === 0 ? 0.24 : -0.24);
        springPts.push(new THREE.Vector3(px, py, 0));
      }
      addLine(springPts, isPotHi ? 0xa78bfa : 0x38bdf8);

      // Mass block
      const box = new THREE.Mesh(
        new THREE.BoxGeometry(0.7, 0.7, 0.7),
        new THREE.MeshStandardMaterial({
          color: isVelHi ? 0x34d399 : isPotHi ? 0xa78bfa : 0x22d3ee,
          emissive: isEqHi ? 0x164e63 : 0x082f49,
          metalness: 0.25,
          roughness: 0.35,
        })
      );
      box.position.set(curX, 0, 0);
      worldGroup.add(box);

      const vx = st.vx?.[idx] ?? 0;
      const ax = acc.vx_dot?.[idx] ?? 0;
      const massOrigin = new THREE.Vector3(curX, 0.55, 0);
      addVectorArrow(massOrigin, new THREE.Vector3(vx, 0, 0), 0.45, isVelHi ? 0x34d399 : 0x10b981, isVelHi);
      addVectorArrow(new THREE.Vector3(curX, -0.55, 0), new THREE.Vector3(ax, 0, 0), 0.14, isAccHi ? 0xf43f5e : 0xa78bfa, isAccHi);

      // Phantom reference comparison oscillator (e.g. undamped baseline)
      if (comparisonSim?.states?.x) {
        const cx = comparisonSim.states.x[Math.min(idx, comparisonSim.states.x.length - 1)] || 0;
        const pBox = new THREE.Mesh(
          new THREE.BoxGeometry(0.68, 0.68, 0.68),
          new THREE.MeshStandardMaterial({ color: 0xf472b6, transparent: true, opacity: 0.38, wireframe: false })
        );
        pBox.position.set(eqX + cx * sc, 0.95, 0);
        worldGroup.add(pBox);
      }
    } else if (systemId === "simple_pendulum") {
      const xs: number[] = cart.x || [];
      const ys: number[] = cart.y || [];
      const l = Math.max(0.3, Number(params.l || 1.2));
      const sc = 2.6 / l;
      const pivot = new THREE.Vector3(0, 1.75, 0);
      addSphere(pivot, 0.11, isEqHi ? 0x22d3ee : 0x94a3b8);

      // Equilibrium vertical dashed axis
      addLine([pivot, new THREE.Vector3(0, 1.75 - l * sc - 0.3, 0)], isEqHi ? 0x22d3ee : 0x334155);

      const bx = (xs[idx] ?? Math.sin(st.theta?.[idx] || 0) * l) * sc;
      const by = 1.75 + (ys[idx] ?? -Math.cos(st.theta?.[idx] || 0) * l) * sc;
      const bobPos = new THREE.Vector3(bx, by, 0);

      // Trail arc
      const start = Math.max(0, idx - 120);
      const trailPts = xs.slice(start, idx + 1).map((x, k) => {
        const j = start + k;
        return new THREE.Vector3(x * sc, 1.75 + (ys[j] ?? -l) * sc, 0);
      });
      addLine(trailPts, 0x38bdf8, 0.8);

      addRod(pivot, bobPos, 0.04, isEqHi ? 0x38bdf8 : 0x94a3b8);
      addSphere(bobPos, 0.24, isPotHi ? 0xa78bfa : isVelHi ? 0x34d399 : 0x22d3ee, isPotHi ? 0x4c1d95 : 0x083344);

      const th = st.theta?.[idx] ?? 0;
      const om = st.omega?.[idx] ?? 0;
      const al = acc.omega_dot?.[idx] ?? 0;
      const tang = new THREE.Vector3(Math.cos(th), Math.sin(th), 0);
      addVectorArrow(bobPos, tang.clone().multiplyScalar(om * l), 0.35, isVelHi ? 0x34d399 : 0x10b981, isVelHi);
      addVectorArrow(bobPos, tang.clone().multiplyScalar(al * l), 0.14, isAccHi ? 0xf43f5e : 0xa78bfa, isAccHi);
    } else if (systemId === "double_pendulum") {
      const x1s: number[] = cart.x1 || [];
      const y1s: number[] = cart.y1 || [];
      const x2s: number[] = cart.x2 || [];
      const y2s: number[] = cart.y2 || [];
      const l1 = Number(params.l1 || 1.0);
      const l2 = Number(params.l2 || 1.0);
      const sc = 2.9 / Math.max(0.5, l1 + l2);
      const pivot = new THREE.Vector3(0, 1.9, 0);
      addSphere(pivot, 0.1, 0x94a3b8);
      addLine([pivot, new THREE.Vector3(0, 1.9 - (l1 + l2) * sc, 0)], isEqHi ? 0x22d3ee : 0x1e293b);

      const p1 = new THREE.Vector3((x1s[idx] || 0) * sc, 1.9 + (y1s[idx] || -l1) * sc, 0);
      const p2 = new THREE.Vector3((x2s[idx] || 0) * sc, 1.9 + (y2s[idx] || -(l1 + l2)) * sc, 0);

      const start = Math.max(0, idx - 180);
      const tipTrail = x2s.slice(start, idx + 1).map((x2, k) => new THREE.Vector3(x2 * sc, 1.9 + (y2s[start + k] || 0) * sc, 0));
      addLine(tipTrail, 0x38bdf8, 0.85);

      addRod(pivot, p1, 0.045, 0x94a3b8);
      addRod(p1, p2, 0.04, 0x64748b);
      addSphere(p1, 0.17, isVelHi ? 0x34d399 : 0x38bdf8);
      addSphere(p2, 0.19, isPotHi ? 0xa78bfa : 0x22d3ee);

      // Chaotic sensitivity phantom comparison overlay!
      if (comparisonSim?.cartesian?.x2) {
        const cCart = comparisonSim.cartesian;
        const cIdx = Math.min(idx, cCart.x2.length - 1);
        const cp1 = new THREE.Vector3((cCart.x1[cIdx] || 0) * sc, 1.9 + (cCart.y1[cIdx] || 0) * sc, 0.08);
        const cp2 = new THREE.Vector3((cCart.x2[cIdx] || 0) * sc, 1.9 + (cCart.y2[cIdx] || 0) * sc, 0.08);
        const cTrail = (cCart.x2 as number[])
          .slice(Math.max(0, cIdx - 180), cIdx + 1)
          .map((cx, k) => new THREE.Vector3(cx * sc, 1.9 + (cCart.y2[Math.max(0, cIdx - 180) + k] || 0) * sc, 0.08));
        addLine(cTrail, 0xf472b6, 0.55);
        addRod(pivot, cp1, 0.03, 0xf472b6, 0.55);
        addRod(cp1, cp2, 0.03, 0xf472b6, 0.55);
        addSphere(cp1, 0.13, 0xf472b6, 0x000000, 0.65);
        addSphere(cp2, 0.14, 0xf472b6, 0x000000, 0.65);
      }
    } else if (systemId === "rotating_rigid_body") {
      const th = st.theta?.[idx] ?? 0;
      const om = st.omega?.[idx] ?? 0;
      const al = acc.omega_dot?.[idx] ?? 0;

      const disk = new THREE.Mesh(
        new THREE.CylinderGeometry(1.75, 1.75, 0.25, 42),
        new THREE.MeshStandardMaterial({
          color: isVelHi ? 0x10b981 : 0x1e3a5f,
          emissive: 0x0b1f3a,
          metalness: 0.45,
          roughness: 0.35,
        })
      );
      disk.rotation.x = Math.PI / 2;
      worldGroup.add(disk);

      // Spoke rotating by angle theta
      const spoke = new THREE.Vector3(Math.cos(th) * 1.72, Math.sin(th) * 1.72, 0.16);
      addRod(new THREE.Vector3(0, 0, 0.16), spoke, 0.06, isEqHi ? 0x22d3ee : 0x38bdf8);
      addSphere(spoke, 0.13, 0x22d3ee);

      // Angular velocity axis out of plane + tangential rim arrow
      addVectorArrow(new THREE.Vector3(0, 0, 0.2), new THREE.Vector3(0, 0, om), 0.45, isVelHi ? 0x34d399 : 0x10b981, isVelHi);
      addVectorArrow(spoke, new THREE.Vector3(-Math.sin(th) * om, Math.cos(th) * om, 0), 0.35, 0x34d399, isVelHi);
      if (Math.abs(al) > 1e-4) {
        addVectorArrow(spoke, new THREE.Vector3(-Math.sin(th) * al, Math.cos(th) * al, 0), 0.4, 0xa78bfa, isAccHi);
      }
    } else if (systemId === "euler_rigid_body") {
      camera.position.set(3.2, 2.2, 6.2);
      camera.lookAt(0, 0, 0);
      const wx = st.wx?.[idx] ?? 0;
      const wy = st.wy?.[idx] ?? 0;
      const wz = st.wz?.[idx] ?? 0;
      const I1 = Number(params.I1 || 1.2);
      const I2 = Number(params.I2 || 2.4);
      const I3 = Number(params.I3 || 3.6);

      // Visual integrated body orientation from omega steps
      const ellip = new THREE.Mesh(
        new THREE.SphereGeometry(1.0, 28, 20),
        new THREE.MeshStandardMaterial({
          color: 0x1e40af,
          emissive: 0x0a1e42,
          wireframe: true,
        })
      );
      ellip.scale.set(Math.sqrt(I1) * 0.7, Math.sqrt(I2) * 0.7, Math.sqrt(I3) * 0.7);
      ellip.rotation.set(wx * 0.35, wy * 0.35, wz * 0.35);
      worldGroup.add(ellip);

      // Principal triad + omega + angular momentum L = (I1*wx, I2*wy, I3*wz)
      const axesHelper = new THREE.AxesHelper(2.2);
      worldGroup.add(axesHelper);
      addVectorArrow(new THREE.Vector3(0, 0, 0), new THREE.Vector3(wx, wy, wz), 0.6, 0x38bdf8, true);
      addVectorArrow(new THREE.Vector3(0, 0, 0), new THREE.Vector3(I1 * wx, I2 * wy, I3 * wz), 0.25, 0x34d399, true);
    }

    renderer.render(scene, camera);
  }, [systemId, simulation, frameIndex, highlightConcept, comparisonSim]);

  return (
    <div className="relative w-full overflow-hidden rounded-lg border border-slate-800 bg-[#070c18]">
      {webglError ? (
        <div
          style={{ height: `${height}px` }}
          className="flex items-center justify-center px-4 text-center text-xs text-slate-400"
        >
          {webglError}
        </div>
      ) : (
        <div ref={containerRef} style={{ height: `${height}px`, width: "100%" }} />
      )}
      {highlightConcept && (
        <div className="pointer-events-none absolute top-2.5 left-3 rounded bg-slate-950/85 border border-cyan-500/40 px-2.5 py-1 text-[11px] text-cyan-300 font-mono">
          Highlight: {highlightConcept}
        </div>
      )}
      {comparisonSim && (
        <div className="pointer-events-none absolute top-2.5 right-3 rounded bg-slate-950/85 border border-pink-500/40 px-2.5 py-1 text-[11px] text-pink-300 font-mono">
          Overlay: Comparison Reference
        </div>
      )}
    </div>
  );
}
