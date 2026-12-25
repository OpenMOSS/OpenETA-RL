/* ==========================================================================
   η₀-RL — Interactive Modules
   - Video Reel with animated progress underline & playback toggle
   - Interactive Aha-Moment 4-Stage Telemetry Debugger
   - Interactive Closed-Loop RLVR & Control-Depth Workflow Inspector
   - Interactive SVG Scaling Curves (Figure 4a OOD & Figure 4b Multi-Harness)
   - Interactive OOD Robustness Slope Chart (LIBERO -> LIBERO-Pro)
   - Dynamic Signed-Delta Benchmark Comparison (Table 1)
   - Tabbed Benchmark / Ablation / Storyboard Views + Tooltips + Lightbox + TOC
   ========================================================================== */

(() => {
  'use strict';

  /* ------------------------------------------------------------------------
     1. Floating Tooltip Engine
     ------------------------------------------------------------------------ */
  const tip = document.getElementById('eta-tooltip');
  const tipTitle = tip.querySelector('strong');
  const tipBody = tip.querySelector('span');

  function showTip(ev, title, body) {
    tipTitle.textContent = title || '';
    tipBody.textContent = body || '';
    tip.classList.add('is-on');
    const pad = 12;
    const tw = tip.offsetWidth || 200;
    const th = tip.offsetHeight || 56;
    const left = Math.min(window.innerWidth - tw - pad, Math.max(pad, ev.clientX + 14));
    const top = Math.max(pad, ev.clientY - th - 14);
    tip.style.left = left + 'px';
    tip.style.top = top + 'px';
  }

  function hideTip() {
    tip.classList.remove('is-on');
  }

  function bindTips(root = document) {
    root.querySelectorAll('[data-tip-title]').forEach((el) => {
      el.addEventListener('mousemove', (e) => showTip(e, el.dataset.tipTitle, el.dataset.tipBody));
      el.addEventListener('mouseleave', hideTip);
    });
  }

  /* ------------------------------------------------------------------------
     2. Mobile Nav & Scroll-Spy TOC
     ------------------------------------------------------------------------ */
  const navToggle = document.getElementById('nav-toggle');
  const navLinks = document.getElementById('nav-links');
  if (navToggle && navLinks) {
    navToggle.addEventListener('click', () => {
      const open = navLinks.classList.toggle('is-open');
      navToggle.setAttribute('aria-expanded', String(open));
    });
    navLinks.querySelectorAll('a').forEach((a) => {
      a.addEventListener('click', () => {
        navLinks.classList.remove('is-open');
        navToggle.setAttribute('aria-expanded', 'false');
      });
    });
  }

  const tocLinks = Array.from(document.querySelectorAll('.toc a, .nav-links a[href^="#"]'));
  const sections = Array.from(document.querySelectorAll('section[data-sec]'));
  if (sections.length) {
    const spy = new IntersectionObserver(
      (entries) => {
        entries.forEach((en) => {
          if (en.isIntersecting) {
            const id = en.target.dataset.sec;
            tocLinks.forEach((a) => {
              a.classList.toggle('is-active', a.getAttribute('href') === '#' + id);
            });
          }
        });
      },
      { rootMargin: '-25% 0px -65% 0px', threshold: 0 }
    );
    sections.forEach((s) => spy.observe(s));
  }

  /* ------------------------------------------------------------------------
     3. Reveal Animations for Bars & Dot Matrices
     ------------------------------------------------------------------------ */
  const animTargets = document.querySelectorAll('.vbar-chart, .hbar-list, .dot-matrix');
  const revObs = new IntersectionObserver(
    (entries) => {
      entries.forEach((en) => {
        if (en.isIntersecting) {
          en.target.classList.add('is-in');
          if (en.target.classList.contains('dot-matrix')) {
            en.target.querySelectorAll('.dot-unit').forEach((d, idx) => {
              d.style.transitionDelay = (idx % 12) * 30 + 'ms';
            });
          }
          revObs.unobserve(en.target);
        }
      });
    },
    { threshold: 0.02, rootMargin: '0px 0px 80px 0px' }
  );
  animTargets.forEach((el) => revObs.observe(el));

  /* ------------------------------------------------------------------------
     4. Lightbox Modal for Figures & Real-Robot Frames
     ------------------------------------------------------------------------ */
  const lb = document.getElementById('lightbox');
  const lbImg = document.getElementById('lightbox-img');
  const lbCap = document.getElementById('lightbox-cap');
  const lbClose = document.getElementById('lightbox-close');

  function openLightbox(src, cap) {
    lbImg.src = src;
    lbImg.alt = cap || '';
    lbCap.textContent = cap || '';
    lb.classList.add('is-open');
  }

  function closeLightbox() {
    lb.classList.remove('is-open');
    lbImg.removeAttribute('src');
  }

  document.querySelectorAll('[data-zoom-src]').forEach((el) => {
    el.addEventListener('click', () => {
      const innerImg = el.querySelector('img');
      const src = el.dataset.zoomSrc === '@img' && innerImg ? innerImg.src : el.dataset.zoomSrc;
      openLightbox(src, el.dataset.zoomCap);
    });
  });
  if (lbClose) lbClose.addEventListener('click', closeLightbox);
  lb.addEventListener('click', (e) => {
    if (e.target === lb) closeLightbox();
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') closeLightbox();
  });

  /* ------------------------------------------------------------------------
     5. Interactive Real-Robot Video Reel (7 Franka + 3 Dual-Arm PiPER Videos)
     ------------------------------------------------------------------------ */
  const REEL_PLATFORMS = {
    franka: [
      {
        id: 'mascot',
        tab: 'Mascot Sketch',
        title: 'Reference-Image Whiteboard Sketching (<span class="eta-rl"><span class="eta-g">η</span><sub>0</sub><span class="eta-hy">-</span>RL</span> Mascot)',
        meta: 'Franka FR3 · 4× · 3-View · Zero-Shot',
        desc: 'Given a digital line-art mascot image, the simulation-trained policy decomposes contours and text strokes into closed-loop Cartesian marker trajectories on a physical whiteboard in one pass.',
        video: 'static/videos/reel/mascot.mp4',
        poster: 'static/images/reel/mascot.jpg',
      },
      {
        id: 'pumpkin',
        tab: 'Pumpkin Sketch',
        title: 'Real-Object Observational Sketching (Physical Pumpkin)',
        meta: 'Franka FR3 · 4× · 3-View · Zero-Shot',
        desc: 'Perceives a real tabletop pumpkin beside the whiteboard through calibrated RGB-D views and translates its 3D silhouette, stem, vertical ribs, and shadow hatching into physical marker strokes.',
        video: 'static/videos/reel/pumpkin.mp4',
        poster: 'static/images/reel/pumpkin.jpg',
      },
      {
        id: 'pyramid',
        tab: 'Cup Pyramid',
        title: 'Five-Cup Two-Tier Pyramid Assembly',
        meta: 'Franka FR3 · 6× · Pauses Trimmed',
        desc: 'Plans and aligns a three-cup base row from five inverted paper cups before bridging two upper-tier cups into a stable pyramid using closed-loop visual verification.',
        video: 'static/videos/reel/pyramid.mp4',
        poster: 'static/images/reel/pyramid.jpg',
      },
      {
        id: 'search',
        tab: 'Block Search',
        title: 'Active Hidden-Block Search & Fall-Recovery Cleanup',
        meta: 'Franka FR3 · 6× · Pauses Trimmed',
        desc: 'Lifts inverted cups to locate a hidden red block, places the block, nests four cups, and executes a horizontal side re-grasp when the tall cup stack tips over.',
        video: 'static/videos/reel/search.mp4',
        poster: 'static/images/reel/search.jpg',
      },
      {
        id: 'plates',
        tab: 'Stack Plates',
        title: 'Three-Plate Nesting (100% vs. 0% Qwen Base)',
        meta: 'Franka FR3 · 100% · Pauses Trimmed',
        desc: 'Computes accurate plate centers and heights in Python from calibrated depth maps to nest blue, pink, and gray shallow circular plates cleanly—where Qwen Base scores 0% due to gross geometric bugs.',
        video: 'static/videos/reel/plates.mp4',
        poster: 'static/images/reel/plates.jpg',
      },
      {
        id: 'slot',
        tab: 'Slot Insertion',
        title: 'Shape-Matching Tight Slot Insertion (60% vs. 0% Base)',
        meta: 'Franka FR3 · 60% · Pauses Trimmed',
        desc: 'Inspects cross-section geometry across three synchronized cameras, aligns the grasped block with the matching cutout on the shape-sorting board, and inserts it under tight clearance.',
        video: 'static/videos/reel/slot.mp4',
        poster: 'static/images/reel/slot.jpg',
      },
      {
        id: 'cleanup',
        tab: 'Clean Table',
        title: 'Multi-Object Basket Cleanup (100% vs. 40% Base)',
        meta: 'Franka FR3 · 100% · Pauses Trimmed',
        desc: 'Sequentially localizes and clears three scattered tabletop objects into the woven basket with 100% reliability across 10 consecutive zero-shot evaluation trials.',
        video: 'static/videos/reel/cleanup.mp4',
        poster: 'static/images/reel/cleanup.jpg',
      },
    ],
    piper: [
      {
        id: 'piper_uncap',
        tab: 'Bottle Uncapping',
        title: 'Bimanual Bottle Uncapping (20% vs. 0% Base · Unseen Embodiment)',
        meta: 'Dual-Arm PiPER · 4× · Pauses Trimmed',
        desc: 'On an unseen dual-arm 6-DoF PiPER without wrist force sensing, one arm lifts and holds the bottle while the other aligns, unscrews the cap, and sets both parts down separately on the table.',
        video: 'static/videos/reel/piper_uncap.mp4',
        poster: 'static/images/reel/piper_uncap.jpg',
      },
      {
        id: 'piper_hanoi',
        tab: 'Tower of Hanoi (2 Rings)',
        title: 'Two-Ring Tower of Hanoi (~4 mm Clearance · 20% vs. 0% Base)',
        meta: 'Dual-Arm PiPER · Full 3-Move · Pauses Trimmed',
        desc: 'Plans all three legal Hanoi moves on its own and threads the blue and red rings onto upright posts with only ~4 mm radial clearance on each side using calibrated overhead and wrist RGB-D views.',
        video: 'static/videos/reel/piper_hanoi.mp4',
        poster: 'static/images/reel/piper_hanoi.jpg',
      },
      {
        id: 'piper_pick',
        tab: 'Pick & Place (Bell Pepper)',
        title: 'Pick & Place with Stalk Re-Grasp (70% vs. 60% Base)',
        meta: 'Dual-Arm PiPER · 2.8× · Pauses Trimmed',
        desc: 'Because the yellow bell pepper body is wider than the parallel gripper opening, the policy inspects wrist views, measures the green stalk, and lifts the pepper cleanly by the stalk into the basket.',
        video: 'static/videos/reel/piper_pick.mp4',
        poster: 'static/images/reel/piper_pick.jpg',
      },
    ],
  };

  const reelVideo = document.getElementById('reel-video');
  const reelNav = document.getElementById('reel-nav');
  const reelPlatBar = document.getElementById('reel-plat-bar');
  const reelTitle = document.getElementById('reel-title');
  const reelDesc = document.getElementById('reel-desc');
  const reelMeta = document.getElementById('reel-meta');
  const reelPlayBtn = document.getElementById('reel-play-btn');
  const reelSeek = document.getElementById('reel-seek');
  const reelTime = document.getElementById('reel-time');
  const reelFsBtn = document.getElementById('reel-fs-btn');

  let activePlat = 'franka';
  let activeReelIdx = 0;
  let isSeeking = false;

  function fmtTime(sec) {
    if (!Number.isFinite(sec) || sec < 0) return '0:00';
    const s = Math.floor(sec);
    const m = Math.floor(s / 60);
    const r = s % 60;
    return m + ':' + (r < 10 ? '0' + r : r);
  }

  function syncReelProgress() {
    if (!reelVideo) return;
    const dur = reelVideo.duration;
    const cur = reelVideo.currentTime || 0;
    const pct = dur && Number.isFinite(dur) ? Math.min(100, Math.max(0, (cur / dur) * 100)) : 0;
    if (reelSeek && !isSeeking) {
      reelSeek.value = String(Math.round(pct * 10));
      reelSeek.style.setProperty('--p', pct.toFixed(2) + '%');
    }
    if (reelTime) {
      reelTime.textContent = fmtTime(cur) + ' / ' + fmtTime(dur);
    }
    const tab = reelNav && reelNav.children[activeReelIdx];
    const bar = tab && tab.querySelector('.reel-rule i');
    if (bar) bar.style.width = pct.toFixed(1) + '%';
  }

  function getReelItems() {
    return REEL_PLATFORMS[activePlat] || REEL_PLATFORMS.franka;
  }

  function renderReelTabs() {
    const items = getReelItems();
    reelNav.innerHTML = '';
    items.forEach((item, idx) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.role = 'tab';
      btn.setAttribute('aria-selected', String(idx === activeReelIdx));
      btn.className = 'reel-tab' + (idx === activeReelIdx ? ' is-active' : '');
      btn.innerHTML = `${item.tab}<span class="reel-rule"><i></i></span>`;
      btn.addEventListener('click', () => selectReel(idx, true));
      reelNav.appendChild(btn);
    });
  }

  function updatePlayButton() {
    if (!reelPlayBtn || !reelVideo) return;
    reelPlayBtn.textContent = reelVideo.paused ? '▶ Play' : '❚❚ Pause';
  }

  function selectReel(idx, autoplay) {
    const items = getReelItems();
    activeReelIdx = idx;
    const item = items[idx];
    reelNav.querySelectorAll('.reel-tab').forEach((t, i) => {
      t.classList.toggle('is-active', i === idx);
      t.setAttribute('aria-selected', String(i === idx));
      const bar = t.querySelector('.reel-rule i');
      if (bar) bar.style.width = '0%';
    });
    if (reelSeek) {
      reelSeek.value = '0';
      reelSeek.style.setProperty('--p', '0%');
    }
    if (reelTime) reelTime.textContent = '0:00 / 0:00';
    reelTitle.innerHTML = item.title;
    reelDesc.textContent = item.desc;
    reelMeta.textContent = item.meta;
    reelVideo.poster = item.poster;
    reelVideo.src = item.video;
    reelVideo.load();
    if (autoplay) {
      reelVideo.play().catch(() => {});
    }
    updatePlayButton();
  }

  if (reelVideo && reelNav) {
    if (reelPlatBar) {
      reelPlatBar.querySelectorAll('.reel-plat-btn').forEach((btn) => {
        btn.addEventListener('click', () => {
          const next = btn.dataset.plat;
          if (next === activePlat) return;
          activePlat = next;
          activeReelIdx = 0;
          reelPlatBar.querySelectorAll('.reel-plat-btn').forEach((b) => {
            b.classList.toggle('is-active', b === btn);
            b.setAttribute('aria-selected', String(b === btn));
          });
          renderReelTabs();
          selectReel(0, true);
        });
      });
    }

    renderReelTabs();
    selectReel(0, false);

    document.querySelectorAll('[data-jump-plat][data-jump-id]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const plat = btn.dataset.jumpPlat;
        const targetId = btn.dataset.jumpId;
        const items = REEL_PLATFORMS[plat] || REEL_PLATFORMS.franka;
        const idx = Math.max(0, items.findIndex((it) => it.id === targetId));
        if (plat !== activePlat) {
          activePlat = plat;
          if (reelPlatBar) {
            reelPlatBar.querySelectorAll('.reel-plat-btn').forEach((b) => {
              const on = b.dataset.plat === plat;
              b.classList.toggle('is-active', on);
              b.setAttribute('aria-selected', String(on));
            });
          }
          renderReelTabs();
        }
        selectReel(idx, true);
        const reelEl = document.querySelector('.reel');
        if (reelEl) reelEl.scrollIntoView({ behavior: 'smooth', block: 'center' });
      });
    });

    reelVideo.addEventListener('click', () => {
      if (reelVideo.paused) reelVideo.play().catch(() => {});
      else reelVideo.pause();
    });
    reelPlayBtn.addEventListener('click', () => {
      if (reelVideo.paused) reelVideo.play().catch(() => {});
      else reelVideo.pause();
    });
    reelVideo.addEventListener('play', updatePlayButton);
    reelVideo.addEventListener('pause', updatePlayButton);
    reelVideo.addEventListener('loadedmetadata', syncReelProgress);
    reelVideo.addEventListener('durationchange', syncReelProgress);
    reelVideo.addEventListener('timeupdate', syncReelProgress);
    reelVideo.addEventListener('seeked', syncReelProgress);

    if (reelSeek) {
      const applySeek = () => {
        const val = Number(reelSeek.value) / 10;
        reelSeek.style.setProperty('--p', val.toFixed(2) + '%');
        if (reelVideo.duration && Number.isFinite(reelVideo.duration)) {
          const target = (val / 100) * reelVideo.duration;
          reelVideo.currentTime = target;
          if (reelTime) reelTime.textContent = fmtTime(target) + ' / ' + fmtTime(reelVideo.duration);
          const tab = reelNav.children[activeReelIdx];
          const bar = tab && tab.querySelector('.reel-rule i');
          if (bar) bar.style.width = val.toFixed(1) + '%';
        }
      };
      reelSeek.addEventListener('pointerdown', () => { isSeeking = true; });
      reelSeek.addEventListener('input', applySeek);
      const endSeek = () => { isSeeking = false; syncReelProgress(); };
      reelSeek.addEventListener('pointerup', endSeek);
      reelSeek.addEventListener('change', endSeek);
    }

    if (reelFsBtn) {
      reelFsBtn.addEventListener('click', () => {
        const stage = reelVideo.closest('.reel-stage') || reelVideo;
        if (document.fullscreenElement) {
          document.exitFullscreen().catch(() => {});
        } else if (stage.requestFullscreen) {
          stage.requestFullscreen().catch(() => {});
        } else if (reelVideo.webkitEnterFullscreen) {
          reelVideo.webkitEnterFullscreen();
        }
      });
    }

    reelVideo.addEventListener('ended', () => {
      const items = getReelItems();
      selectReel((activeReelIdx + 1) % items.length, true);
    });
  }

  /* ------------------------------------------------------------------------
     6. Interactive Embodied "Aha Moment" 4-Stage Debugger (Figure 2 / Case 9)
     ------------------------------------------------------------------------ */
  const AHA_STAGES = [
    {
      label: 'Stage 1 · RGB-D Perception & Grounding',
      title: 'Segments 3D Cake & Stand-Mixer Bowl Masks',
      text: 'Captures multi-view RGB-D frames into obs/ and runs point-cloud segmentation to localize both the cake grasp centroid and the stand-mixer bowl beneath the overhanging mixer head.',
      quote: null,
      facts: [
        ['Workspace input', 'RGB-D PNG + float32 depth .npy'],
        ['Estimated obstacle', 'Overhanging stand-mixer head box'],
      ],
    },
    {
      label: 'Stage 2 · Telemetry Inspection',
      title: 'Control Stall at Mixer Head (z = 1.21 m, 30.4 N)',
      text: 'After stalling under default operational-space control (z stuck at 1.21 m), loads the 100 Hz proprioceptive and force log in Python to inspect tracking error and contact forces, then checks forward kinematics against the mixer-head box estimated from RGB-D segmentation.',
      quote: '“All four IK solutions have wrist1 inside the head box (distance 0.000)!!”',
      facts: [
        ['Peak transient contact', '30.4 N (within sustained veto)'],
        ['Diagnosis', 'OSC null-space posture jam at wrist1'],
      ],
    },
    {
      label: 'Stage 3 · Self-Diagnosis & Recovery',
      title: 'Constrained IK & Joint-Space PD Reconfiguration',
      text: 'Solves constrained collision-free IK to clear the head box, switches to joint-space PD control (joint_pd) to reconfigure the 7-DoF arm, then restores operational-space control (osc) with the new collision-free null-space posture.',
      quote: 'osc (stalled) → joint_pd (reconfigure 7-DoF) → osc (collision-free null space)',
      facts: [
        ['Controller switch', 'set_controller(mode="joint_pd")'],
        ['Clearance result', 'Wrist1 & elbow clear mixer overhang'],
      ],
    },
    {
      label: 'Stage 4 · Place & Verify (PASS)',
      title: 'Cake Seated Inside Bowl with Zero Safety Violations',
      text: 'With the reconfigured posture clearing the mixer head, the policy lowers the cake cleanly into the stand-mixer bowl, verifies the final state from updated RGB-D views, and finishes with zero safety violations.',
      quote: null,
      facts: [
        ['Verifier outcome', 'PASS (task complete)'],
        ['Safety vetoes', '0 violations (peak 30.4 N < limit)'],
      ],
    },
  ];

  const ahaCards = document.querySelectorAll('.aha-card');
  const ahaLbl = document.getElementById('aha-console-label');
  const ahaTitle = document.getElementById('aha-console-title');
  const ahaText = document.getElementById('aha-console-text');
  const ahaTrace = document.getElementById('aha-console-trace');

  function setAhaStage(idx) {
    const st = AHA_STAGES[idx];
    ahaCards.forEach((c, i) => {
      c.classList.toggle('is-active', i === idx);
      c.setAttribute('aria-selected', String(i === idx));
    });
    ahaLbl.textContent = st.label;
    ahaTitle.textContent = st.title;
    ahaText.textContent = st.text;
    if (ahaTrace) {
      const qHtml = st.quote ? `<blockquote>${st.quote}</blockquote>` : '';
      const fHtml = st.facts
        .map(([k, v]) => `<span><strong>${k}:</strong> ${v}</span>`)
        .join('');
      ahaTrace.innerHTML = `${qHtml}<div class="aha-trace-meta">${fHtml}</div>`;
    }
  }

  if (ahaCards.length) {
    ahaCards.forEach((c, i) => c.addEventListener('click', () => setAhaStage(i)));
    setAhaStage(1);
  }

  /* ------------------------------------------------------------------------
     7. Interactive Closed-Loop RLVR & Control-Depth Inspector (.wf-panel)
     ------------------------------------------------------------------------ */
  const WF_MODES = {
    loop: {
      steps: [
        {
          label: 'Step 01 · Multimodal Coding Policy',
          title: 'Qwen3.8-27B Across Five Coding Harnesses',
          desc: 'Trained uniformly across five open-source coding harnesses (pi, kimi_code, codex, opencode, deepseek_harness) without altering core harness logic. Uses native bash/read/write/edit tools and Python robotics libraries over four thin MCP boundary calls.',
          specs: [
            ['Base model', 'Qwen3.8-27B (0 demos)'],
            ['Cross-harness parity', '<2.5 pp spread over 510K rollouts'],
            ['Reasoning effort mix', 'low (25%) · medium (50%) · xhigh (25%)'],
            ['Interface randomization', 'MCP schema variants + cuRobo toggle'],
          ],
        },
        {
          label: 'Step 02 · Kernel Sandbox',
          title: 'Denylist-Only Transparency & robot_sdk',
          desc: 'A Linux Landlock LSM + per-episode UID sandbox blocks only simulator internals, scene ground truth, and evaluator state while mounting URDF/MJCF geometry, joint/torque limits, host controller math, and 100 Hz telemetry read-only in workspace files.',
          specs: [
            ['Workspace assets', 'robot/ (URDF, limits) · robot_sdk/'],
            ['Sensor storage', 'obs/ (RGB-D PNG/.npy, 100 Hz .npz)'],
            ['Motion planning', 'Opt-in cuRobo (Python lib / MCP)'],
            ['Impact', 'Resolved Step 280–312 decoding collapse'],
          ],
        },
        {
          label: 'Step 03 · Offline Verifier',
          title: 'Binary Completion & Physical Safety Vetoes',
          desc: 'On submit(), an isolated verifier outputs binary task completion v_e ∈ {0,1} incorporating physical force vetoes, paired with an effort-conditioned pass-only length penalty gated on |P_g| ≥ 2 passing rollouts.',
          specs: [
            ['Force vetoes', '125 N transient · 115–150 N Franka'],
            ['Channel weighting', '1 : 1 : 5 (think : tool : content)'],
            ['Penalty cap', '0.10 (active only when |P_g| ≥ 2)'],
            ['Audit hook', 'submit() logs completion rationale'],
          ],
        },
        {
          label: 'Step 04 · Coding-Agent Auditing',
          title: 'Pre-Admission & Online Environment Auditing',
          desc: 'Before admitting tasks and throughout RL, coding agents audit rollouts—prioritizing believed-done mismatches where the agent judges the goal met from sensor evidence yet fails verification—to disambiguate prompts, patch physics bugs, and close reward hacks.',
          specs: [
            ['Admission screen', '8-seed checkpoint pilot + 5-layer audit'],
            ['Curriculum expansion', '58 → 186 active training tasks'],
            ['Prompt ambiguity finding', '85.7% of raw-prompt gaps = missing conventions'],
            ['Active pass-rate band', '50%–60% via dynamic task reweighting'],
          ],
        },
        {
          label: 'Step 05 · Async RLVR Trainer',
          title: 'Drift-Free Off-Policy RLVR (436 Steps)',
          desc: 'vLLM rollout workers lag the FSDP2 + Ulysses (SP=8) learner by up to 4 optimizer steps. Episode-normalized Dr.GRPO combines top-32 score-centered TIS, turn-level segment rebalancing, and two-group FP32 AdamW.',
          specs: [
            ['Batch composition', '64 mixed groups × 8 eps (512 eps/step)'],
            ['Off-policy correction', 'Top-32 score-centered TIS (C_TIS = 2.0)'],
            ['Defect rebalancing', 'Sign-aware, mass-conserving (κ = 1.5)'],
            ['Optimizer stability', 'FP32 AdamW · vocab ε = 5×10⁻⁸'],
          ],
        },
      ],
    },
    stack: {
      steps: [
        {
          label: 'Layer 01 · Observation',
          title: 'Disk-Backed RGB-D & 100 Hz Telemetry',
          desc: 'Heavy sensor payloads bypass MCP responses and land directly in obs/—including RGB views, float32 depth arrays, camera calibration, and 100 Hz proprioceptive traces for visual inspection or Python geometry.',
          code: `observe(views=["front", "wrist", "side"],\n        point_queries=[[u1, v1], [u2, v2]])\n# -> obs/call_001/{*_rgb.png, *_depth.npy, cameras.json}`,
          specs: [
            ['Default overhead', 'Zero MCP image/array bloat'],
            ['Telemetry rate', '100 Hz proprioception + 6-axis wrench'],
          ],
        },
        {
          label: 'Layer 02 · Planning (Opt-In)',
          title: 'Collision-Free cuRobo & Batched IK',
          desc: 'Opt-in cuRobo access (randomized between Python library imports and MCP tool calls during RL) supports collision-free motion planning, pre-execution reachability checks, and batched IK over candidate grasps.',
          code: `plan = curobo.plan_motion(\n         start_q=q_now, goal_pose=grasp_pose)`,
          specs: [
            ['Dual-arm RoboTwin 2.0', '99.1% emergent cuRobo adoption'],
            ['RL regularization', 'Dropout + Python-lib / MCP toggling'],
          ],
        },
        {
          label: 'Layer 03 · Controller & Trajectory',
          title: 'Switchable Controllers & Tick-Native Trajectories',
          desc: 'Episodes initialize in 100 Hz OSC, while allowing online switching to joint_pd, ik_pd, or compliant Z-axis force control and tick-level .npz trajectories with explicit timestamps, gains, and stop conditions.',
          code: `set_controller(mode="osc", kp_pos=150,\n               compliance_z=True, force_target_z_n=8)\nexecute(trajectory_file="arc.npz",\n        stop_conditions={"max_force_n": 40.0})`,
          specs: [
            ['RoboCasa usage', '76.8% controller tuning vs. 13.5% RoboTwin'],
            ['Available modes', 'osc · ik_pd · joint_pd · compliance_z'],
          ],
        },
        {
          label: 'Layer 04 · Real-Time Custom Laws',
          title: 'Hot-Loaded 100 Hz Control Injection',
          desc: 'Because robot_sdk/ mounts the host control_math.py and controllers.py read-only, the agent can inspect, modify, and hot-load custom compute_action(obs, goal) laws over full Jacobians, mass matrices, and raw wrenches.',
          code: `def compute_action(obs, goal):\n  J = obs["ee_jacobian"]      # 6×7\n  w = obs["wrench_raw_world"] # 100 Hz\n  return impedance_law(J, obs["M"], w)\nset_controller(mode="custom", code_path=...)`,
          specs: [
            ['Execution safety', 'Dry-run validated in isolated Landlock process'],
            ['Loop frequency', '100 Hz (Franka) / 62.5 Hz (ALOHA)'],
          ],
        },
      ],
    },
  };

  let wfMode = 'loop';
  let wfStep = 0;
  let wfPlaying = false;
  let wfTimer = null;

  const wfModeBtns = document.querySelectorAll('[data-wf-mode]');
  const wfPlayBtn = document.getElementById('wf-play-btn');
  const wfSvgLoop = document.getElementById('wf-svg-loop');
  const wfSvgStack = document.getElementById('wf-svg-stack');
  const wfStepLabel = document.getElementById('wf-step-label');
  const wfTitle = document.getElementById('wf-title');
  const wfDesc = document.getElementById('wf-desc');
  const wfCode = document.getElementById('wf-code');
  const wfSpecs = document.getElementById('wf-specs');

  function renderWorkflow() {
    const cfg = WF_MODES[wfMode];
    const st = cfg.steps[wfStep];

    wfModeBtns.forEach((b) => b.classList.toggle('is-active', b.dataset.wfMode === wfMode));
    wfSvgLoop.style.display = wfMode === 'loop' ? 'block' : 'none';
    wfSvgStack.style.display = wfMode === 'stack' ? 'block' : 'none';

    const activeSvg = wfMode === 'loop' ? wfSvgLoop : wfSvgStack;
    activeSvg.querySelectorAll('.wf-node').forEach((n) => {
      const idx = Number(n.dataset.wfIdx);
      n.classList.toggle('is-active', idx === wfStep);
      n.classList.toggle('is-done', idx < wfStep);
    });
    activeSvg.querySelectorAll('.wf-path').forEach((p) => {
      const idx = Number(p.dataset.wfEdge);
      p.classList.toggle('is-active', idx === wfStep);
    });

    wfStepLabel.textContent = st.label;
    wfTitle.textContent = st.title;
    wfDesc.textContent = st.desc;
    if (wfCode) {
      if (st.code) {
        wfCode.style.display = 'block';
        wfCode.textContent = st.code;
      } else {
        wfCode.style.display = 'none';
      }
    }
    if (wfSpecs && st.specs) {
      wfSpecs.innerHTML = st.specs
        .map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`)
        .join('');
    }
  }

  function resetWfTimer() {
    if (wfTimer) clearInterval(wfTimer);
    if (!wfPlaying) return;
    wfTimer = setInterval(() => {
      const n = WF_MODES[wfMode].steps.length;
      wfStep = (wfStep + 1) % n;
      renderWorkflow();
    }, 5200);
  }

  if (wfSvgLoop && wfSvgStack) {
    wfModeBtns.forEach((b) => {
      b.addEventListener('click', () => {
        wfMode = b.dataset.wfMode;
        wfStep = 0;
        renderWorkflow();
        resetWfTimer();
      });
    });

    [wfSvgLoop, wfSvgStack].forEach((svg) => {
      svg.querySelectorAll('.wf-node').forEach((n) => {
        n.addEventListener('click', () => {
          wfStep = Number(n.dataset.wfIdx);
          renderWorkflow();
          resetWfTimer();
        });
      });
    });

    if (wfPlayBtn) {
      wfPlayBtn.addEventListener('click', () => {
        wfPlaying = !wfPlaying;
        wfPlayBtn.textContent = wfPlaying ? '❚❚ Pause' : '▶ Auto-Cycle';
        resetWfTimer();
      });
    }

    renderWorkflow();
  }

  /* ------------------------------------------------------------------------
     8. Generic Underline Tab Switcher (Charts & Storyboards — excludes #mb-panel)
     ------------------------------------------------------------------------ */
  document.querySelectorAll('[data-tab-group]').forEach((group) => {
    if (group.id === 'mb-panel') return;
    const tabs = group.querySelectorAll('.chart-tab');
    const panes = group.querySelectorAll('.tab-pane');
    tabs.forEach((tab) => {
      tab.addEventListener('click', () => {
        const key = tab.dataset.tab;
        tabs.forEach((t) => t.classList.toggle('is-active', t.dataset.tab === key));
        panes.forEach((p) => {
          const on = p.dataset.pane === key;
          p.classList.toggle('is-active', on);
          if (on) {
            p.querySelectorAll('.vbar-chart, .hbar-list').forEach((el) => {
              el.classList.remove('is-in');
              void el.offsetWidth;
              requestAnimationFrame(() => el.classList.add('is-in'));
            });
            p.querySelectorAll('.svg-chart-wrap').forEach((el) => {
              if (typeof el._animateDraw === 'function') el._animateDraw();
            });
          }
        });
      });
    });
  });

  /* ------------------------------------------------------------------------
     8b. Dynamic Interactive Main Benchmark Chart (Table 1)
     ------------------------------------------------------------------------ */
  const MB_BENCHMARKS = [
    { id: 'libero', group: 'std', name: 'LIBERO', sub: '40 tasks', base: 9.7, pear: 72.0, neso: 26.5, ours: 87.0, note: '40 standard LIBERO tasks (5 seeds)' },
    { id: 'robocasa', group: 'std', name: 'RoboCasa', sub: '47 kitchen tasks', base: 8.2, pear: 25.1, neso: 28.9, ours: 60.9, note: '>2.1× strongest baseline across 47 kitchen tasks' },
    { id: 'robotwin', group: 'std', name: 'RoboTwin 2.0', sub: '50 bimanual tasks', base: 14.5, pear: 17.2, neso: 10.8, ours: 66.0, note: '>3.8× strongest baseline across 50 bimanual tasks' },
    { id: 'liberopro', group: 'unseen', name: 'LIBERO-Pro', sub: '200 OOD', base: 8.8, pear: 61.5, neso: 23.9, ours: 82.2, note: '200 unseen perturbed tasks across 5 axes' },
    { id: 'pickup', group: 'unseen', name: 'Pick-up', sub: 'RoboDojo', base: 26.7, pear: 39.9, neso: 60.0, ours: 69.3, note: 'Zero-shot unseen simulator (64.0% raw prompt)' },
    { id: 'bowls', group: 'unseen', name: 'Stack Bowls', sub: 'RoboDojo', base: 0.0, pear: 0.7, neso: 4.0, ours: 28.7, note: 'Zero-shot unseen simulator' },
    { id: 'solveeq', group: 'unseen', name: 'Solve Eq.', sub: 'RoboDojo', base: 0.0, pear: 12.2, neso: 11.3, ours: 21.3, note: 'Zero-shot unseen simulator' },
    { id: 'vlabench', group: 'unseen', name: 'VLABench', sub: '50 unseen sim', base: 24.0, pear: 17.2, neso: 3.6, ours: 76.0, note: 'Unseen simulator · 5 official tracks (50 tasks × 5 eps)' },
  ];

  const MB_SERIES = [
    { key: 'base', label: 'Qwen Base', short: 'Base', barClass: 'is-base' },
    { key: 'pear', label: 'PEAR', short: 'PEAR', barClass: 'is-pear' },
    { key: 'neso', label: 'Neso-27B', short: 'Neso', barClass: 'is-neso' },
    { key: 'ours', label: 'η₀-RL (Ours)', short: 'η₀-RL', barClass: 'is-ours', isOurs: true },
  ];

  const mbPanel = document.getElementById('mb-panel');
  const mbBarWrap = document.getElementById('mb-bar-wrap');
  const mbSlopeWrap = document.getElementById('mb-slope-wrap');
  const mbChart = document.getElementById('mb-vbar-chart');
  const mbGrid = document.getElementById('mb-vbar-grid');
  const mbLabels = document.getElementById('mb-vbar-labels');
  const mbLegend = document.getElementById('mb-legend');
  const mbReadout = document.getElementById('mb-live-readout');
  const mbModeSwitch = document.getElementById('mb-mode-switch');
  const mbTable = document.getElementById('mb-table');

  let mbTab = 'mb-std';
  let mbMetric = 'abs'; // 'abs' | 'delta'
  const mbVisible = { base: true, pear: true, neso: true, ours: true };
  let mbRafIds = [];

  function cancelMbAnims() {
    mbRafIds.forEach((id) => cancelAnimationFrame(id));
    mbRafIds = [];
  }

  function animateValText(el, from, to, isDelta, duration) {
    const start = performance.now();
    const fmt = (v) => (isDelta ? (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(1) : v.toFixed(1));
    function step(now) {
      const p = Math.min(1, (now - start) / duration);
      const ease = 1 - Math.pow(1 - p, 3);
      el.textContent = fmt(from + (to - from) * ease);
      if (p < 1) mbRafIds.push(requestAnimationFrame(step));
      else el.textContent = fmt(to);
    }
    mbRafIds.push(requestAnimationFrame(step));
  }

  function getMbItems() {
    if (mbTab === 'mb-std') return MB_BENCHMARKS.filter((b) => b.group === 'std');
    if (mbTab === 'mb-unseen') return MB_BENCHMARKS.filter((b) => b.group === 'unseen');
    return MB_BENCHMARKS;
  }

  function computeDeltaPill(b) {
    if (!mbVisible.ours) return '';
    const activePeers = MB_SERIES.filter((s) => !s.isOurs && mbVisible[s.key] && !(mbMetric === 'delta' && s.key === 'base'));
    if (!activePeers.length) return mbMetric === 'delta' ? `+${(b.ours - b.base).toFixed(1)} pp` : `${b.ours.toFixed(1)}%`;
    let bestPeer = activePeers[0];
    activePeers.forEach((s) => {
      if (b[s.key] > b[bestPeer.key]) bestPeer = s;
    });
    const diff = b.ours - b[bestPeer.key];
    if (mbTab === 'mb-all') return `+${diff.toFixed(1)}`;
    if (mbTab === 'mb-unseen') return `+${diff.toFixed(1)} pp`;
    return `+${diff.toFixed(1)} pp vs ${bestPeer.short}`;
  }

  function updateMbReadout(hoverText) {
    if (!mbReadout) return;
    if (hoverText) {
      mbReadout.innerHTML = hoverText;
      return;
    }
    const items = getMbItems();
    const meanOurs = items.reduce((s, b) => s + b.ours, 0) / items.length;
    const activePeers = MB_SERIES.filter((s) => !s.isOurs && mbVisible[s.key]);
    if (mbMetric === 'delta') {
      const meanGain = items.reduce((s, b) => s + (b.ours - b.base), 0) / items.length;
      mbReadout.innerHTML = `Mean RLVR gain (${items.length} suites): <strong>+${meanGain.toFixed(1)} pp</strong> over Qwen Base`;
      return;
    }
    if (activePeers.length) {
      const meanMargin = items.reduce((s, b) => {
        const best = Math.max(...activePeers.map((p) => b[p.key]));
        return s + (b.ours - best);
      }, 0) / items.length;
      mbReadout.innerHTML = `Mean across ${items.length} suites: <strong>${meanOurs.toFixed(1)}%</strong> (+${meanMargin.toFixed(1)} pp avg margin)`;
    } else {
      if (mbReadout) {
      mbReadout.innerHTML = `Mean <span class="eta-rl"><span class="eta-g">η</span><sub>0</sub><span class="eta-hy">-</span>RL</span> across ${items.length} suites: <strong>${meanOurs.toFixed(1)}%</strong>`;
    }
    }
  }

  function setMbSpotlight(seriesKey, benchId) {
    if (!mbChart) return;
    if (seriesKey) {
      mbChart.classList.add('has-spotlight');
      mbChart.querySelectorAll('.vbar-col').forEach((c) => c.classList.toggle('is-spot', c.dataset.series === seriesKey));
      if (mbLegend) {
        mbLegend.querySelectorAll('.legend-chip').forEach((ch) => ch.classList.toggle('is-spotlight', ch.dataset.series === seriesKey));
      }
      if (mbTable) {
        mbTable.classList.add('has-row-spot');
        mbTable.querySelectorAll('tbody tr').forEach((tr) => tr.classList.toggle('is-row-spot', tr.dataset.series === seriesKey));
      }
    } else {
      mbChart.classList.remove('has-spotlight');
      mbChart.querySelectorAll('.vbar-col').forEach((c) => c.classList.remove('is-spot'));
      if (mbLegend) mbLegend.querySelectorAll('.legend-chip').forEach((ch) => ch.classList.remove('is-spotlight'));
      if (mbTable) {
        mbTable.classList.remove('has-row-spot');
        mbTable.querySelectorAll('tbody tr').forEach((tr) => tr.classList.remove('is-row-spot'));
      }
    }
    if (benchId) {
      mbChart.classList.add('has-group-spot');
      mbChart.querySelectorAll('.vbar-group').forEach((g) => g.classList.toggle('is-group-spot', g.dataset.bench === benchId));
      if (mbTable) {
        mbTable.querySelectorAll('[data-bench]').forEach((cell) => cell.classList.toggle('is-col-spot', cell.dataset.bench === benchId));
      }
    } else {
      mbChart.classList.remove('has-group-spot');
      mbChart.querySelectorAll('.vbar-group').forEach((g) => g.classList.remove('is-group-spot'));
      if (mbTable) mbTable.querySelectorAll('[data-bench]').forEach((cell) => cell.classList.remove('is-col-spot'));
    }
  }

  function getMbAxis(items, isDelta) {
    if (!isDelta) {
      return { minAxis: 0, maxAxis: 100, span: 100, zeroPct: 0, ticks: [0, 25, 50, 75, 100], hasNeg: false };
    }
    let hasNeg = false;
    items.forEach((b) => {
      MB_SERIES.forEach((s) => {
        if (s.key !== 'base' && mbVisible[s.key] && b[s.key] - b.base < 0) hasNeg = true;
      });
    });
    if (hasNeg) {
      const minAxis = -30;
      const maxAxis = 80;
      const span = maxAxis - minAxis;
      return { minAxis, maxAxis, span, zeroPct: ((0 - minAxis) / span) * 100, ticks: [-20, 0, 20, 40, 60, 80], hasNeg: true };
    }
    return { minAxis: 0, maxAxis: 80, span: 80, zeroPct: 0, ticks: [0, 20, 40, 60, 80], hasNeg: false };
  }

  function computeBarGeom(val, axis) {
    const isNeg = val < 0;
    const rawPct = (Math.abs(val) / axis.span) * 100;
    const barPct = isNeg ? Math.max(1.8, Math.min(axis.zeroPct - 2, rawPct)) : Math.max(1.2, Math.min(100 - axis.zeroPct, rawPct));
    const barBottom = isNeg ? axis.zeroPct - barPct : axis.zeroPct;
    const tipPct = isNeg ? axis.zeroPct - barPct : axis.zeroPct + barPct;
    return { isNeg, barPct, barBottom, tipPct };
  }

  function renderMbBars(animateFromZero) {
    if (!mbGrid || !mbLabels || !mbChart) return;
    cancelMbAnims();
    const items = getMbItems();
    const isDelta = mbMetric === 'delta';
    const axis = getMbAxis(items, isDelta);

    mbChart.classList.toggle('is-compact', mbTab === 'mb-all');
    mbChart.classList.toggle('is-medium', mbTab === 'mb-unseen');
    mbChart.classList.toggle('has-neg', axis.hasNeg);
    const mbScrollHint = document.getElementById('mb-scroll-hint');
    if (mbScrollHint) mbScrollHint.classList.toggle('is-needed', mbTab === 'mb-all' || mbTab === 'mb-unseen');

    let gridHtml = axis.ticks
      .map((t) => {
        const yPct = ((t - axis.minAxis) / axis.span) * 100;
        const lbl = isDelta ? (t > 0 ? '+' + t : t < 0 ? '−' + Math.abs(t) : '0') : t + '%';
        return `<div class="vbar-hline${t === 0 && axis.hasNeg ? ' is-zero' : ''}" style="bottom:${yPct.toFixed(2)}%;"><span>${lbl}</span></div>`;
      })
      .join('');
    gridHtml += `<div class="vbar-crosshair" id="mb-crosshair"><span></span></div>`;

    items.forEach((b, gIdx) => {
      const deltaText = computeDeltaPill(b);
      let colsHtml = '';
      MB_SERIES.forEach((s, sIdx) => {
        const raw = b[s.key];
        const val = isDelta ? raw - b.base : raw;
        const g = computeBarGeom(val, axis);
        const hidden = !mbVisible[s.key] || (isDelta && s.key === 'base');
        const tipBody = isDelta
          ? `${val >= 0 ? '+' : '−'}${Math.abs(val).toFixed(1)} pp vs Qwen Base (${raw.toFixed(1)}% abs) · ${b.note}`
          : `${raw.toFixed(1)}% · ${b.note}`;
        const initBottom = animateFromZero ? axis.zeroPct : g.barBottom;
        const initHeight = animateFromZero ? 0 : g.barPct;
        const initValStyle = g.isNeg
          ? `bottom:calc(${(animateFromZero ? axis.zeroPct : g.barBottom).toFixed(2)}% - 15px);`
          : `bottom:calc(${(animateFromZero ? axis.zeroPct : g.tipPct).toFixed(2)}% + 3px);`;
        colsHtml += `<div class="vbar-col${s.isOurs ? ' is-ours' : ''}${g.isNeg ? ' is-neg' : ''}${hidden ? ' is-hidden' : ''}" data-series="${s.key}" data-bench="${b.id}" data-val="${val.toFixed(1)}" data-tip-pct="${g.tipPct.toFixed(2)}" data-bar-bottom="${g.barBottom.toFixed(2)}" data-bar-height="${g.barPct.toFixed(2)}" data-raw="${raw.toFixed(1)}" data-tip-title="${b.name} · ${s.label}" data-tip-body="${tipBody}">
          <span class="vbar-val" style="${initValStyle}">${animateFromZero ? (isDelta ? '+0.0' : '0.0') : (isDelta ? (val >= 0 ? '+' : '−') + Math.abs(val).toFixed(1) : raw.toFixed(1))}</span>
          <div class="vbar-bar ${s.barClass}${g.isNeg ? ' is-neg' : ''}" style="bottom:${initBottom.toFixed(2)}%; height:${initHeight.toFixed(2)}%; transition-delay:${(gIdx * 4 + sIdx) * 28}ms;"></div>
        </div>`;
      });
      gridHtml += `<div class="vbar-group" data-bench="${b.id}">
        <span class="vbar-delta" style="transition-delay:${gIdx * 70 + 220}ms;">${deltaText}</span>
        <div class="vbar-bars">${colsHtml}</div>
      </div>`;
    });

    mbGrid.innerHTML = gridHtml;
    mbLabels.innerHTML = items.map((b) => `<div class="vbar-lbl" data-bench="${b.id}">${b.name}<small>${b.sub}</small></div>`).join('');

    const crosshair = document.getElementById('mb-crosshair');
    const crosshairLbl = crosshair ? crosshair.querySelector('span') : null;

    mbGrid.querySelectorAll('.vbar-col').forEach((col) => {
      col.addEventListener('mouseenter', () => {
        const sKey = col.dataset.series;
        const bId = col.dataset.bench;
        const tipPct = Number(col.dataset.tipPct);
        const val = Number(col.dataset.val);
        const raw = Number(col.dataset.raw);
        const sObj = MB_SERIES.find((s) => s.key === sKey);
        const bObj = MB_BENCHMARKS.find((b) => b.id === bId);
        setMbSpotlight(sKey, null);
        if (crosshair && crosshairLbl) {
          crosshair.style.bottom = tipPct + '%';
          crosshairLbl.textContent = isDelta ? `${val >= 0 ? '+' : '−'}${Math.abs(val).toFixed(1)}` : `${raw.toFixed(1)}%`;
          crosshair.classList.add('is-on');
        }
        updateMbReadout(`${bObj.name} · ${sObj.isOurs ? '<span class="eta-rl"><span class="eta-g">η</span><sub>0</sub><span class="eta-hy">-</span>RL</span> (Ours)' : sObj.label}: <strong>${raw.toFixed(1)}%</strong> (${!sObj.isOurs ? '<span class="eta-rl"><span class="eta-g">η</span><sub>0</sub><span class="eta-hy">-</span>RL</span> leads by +' + (bObj.ours - raw).toFixed(1) + ' pp' : '+' + (bObj.ours - bObj.base).toFixed(1) + ' pp vs Base'})`);
      });
      col.addEventListener('mouseleave', () => {
        setMbSpotlight(null, null);
        if (crosshair) crosshair.classList.remove('is-on');
        updateMbReadout();
      });
    });

    bindTips(mbGrid);
    updateMbReadout();

    if (animateFromZero) {
      mbChart.classList.remove('is-in');
      void mbChart.offsetWidth;
      requestAnimationFrame(() => {
        mbChart.classList.add('is-in');
        mbGrid.querySelectorAll('.vbar-col').forEach((col, idx) => {
          const bar = col.querySelector('.vbar-bar');
          const valEl = col.querySelector('.vbar-val');
          const targetBottom = col.dataset.barBottom;
          const targetHeight = col.dataset.barHeight;
          const targetTip = col.dataset.tipPct;
          const targetVal = Number(col.dataset.val);
          const isNeg = col.classList.contains('is-neg');
          if (bar) {
            bar.style.bottom = targetBottom + '%';
            bar.style.height = targetHeight + '%';
          }
          if (valEl) {
            valEl.style.bottom = isNeg ? `calc(${targetBottom}% - 15px)` : `calc(${targetTip}% + 3px)`;
            if (!col.classList.contains('is-hidden')) {
              setTimeout(() => animateValText(valEl, 0, targetVal, isDelta, 520), idx * 24);
            }
          }
        });
      });
    } else {
      mbChart.classList.add('is-in');
    }
  }

  function morphMbValues() {
    if (!mbGrid || !mbChart) return;
    cancelMbAnims();
    const items = getMbItems();
    const isDelta = mbMetric === 'delta';
    const axis = getMbAxis(items, isDelta);
    mbChart.classList.toggle('has-neg', axis.hasNeg);

    // Replace gridlines cleanly to support 5 or 6 ticks (including negative ticks & zero baseline)
    mbGrid.querySelectorAll('.vbar-hline').forEach((hl) => hl.remove());
    const firstChild = mbGrid.firstChild;
    axis.ticks.forEach((t) => {
      const yPct = ((t - axis.minAxis) / axis.span) * 100;
      const lbl = isDelta ? (t > 0 ? '+' + t : t < 0 ? '−' + Math.abs(t) : '0') : t + '%';
      const hl = document.createElement('div');
      hl.className = 'vbar-hline' + (t === 0 && axis.hasNeg ? ' is-zero' : '');
      hl.style.bottom = yPct.toFixed(2) + '%';
      hl.innerHTML = `<span>${lbl}</span>`;
      mbGrid.insertBefore(hl, firstChild);
    });

    items.forEach((b) => {
      const grp = mbGrid.querySelector(`.vbar-group[data-bench="${b.id}"]`);
      if (!grp) return;
      const pill = grp.querySelector('.vbar-delta');
      if (pill) pill.textContent = computeDeltaPill(b);
      MB_SERIES.forEach((s) => {
        const col = grp.querySelector(`.vbar-col[data-series="${s.key}"]`);
        if (!col) return;
        const oldVal = Number(col.dataset.val);
        const raw = b[s.key];
        const newVal = isDelta ? raw - b.base : raw;
        const g = computeBarGeom(newVal, axis);
        const hidden = !mbVisible[s.key] || (isDelta && s.key === 'base');
        col.classList.toggle('is-hidden', hidden);
        col.classList.toggle('is-neg', g.isNeg);
        col.dataset.val = newVal.toFixed(1);
        col.dataset.tipPct = g.tipPct.toFixed(2);
        col.dataset.barBottom = g.barBottom.toFixed(2);
        col.dataset.barHeight = g.barPct.toFixed(2);
        col.dataset.tipBody = isDelta
          ? `${newVal >= 0 ? '+' : '−'}${Math.abs(newVal).toFixed(1)} pp vs Qwen Base (${raw.toFixed(1)}% abs) · ${b.note}`
          : `${raw.toFixed(1)}% · ${b.note}`;
        const bar = col.querySelector('.vbar-bar');
        const valEl = col.querySelector('.vbar-val');
        if (bar) {
          bar.classList.toggle('is-neg', g.isNeg);
          bar.style.transitionDelay = '0ms';
          bar.style.bottom = g.barBottom.toFixed(2) + '%';
          bar.style.height = g.barPct.toFixed(2) + '%';
        }
        if (valEl) {
          valEl.style.bottom = g.isNeg ? `calc(${g.barBottom.toFixed(2)}% - 15px)` : `calc(${g.tipPct.toFixed(2)}% + 3px)`;
          if (!hidden) animateValText(valEl, oldVal, newVal, isDelta, 440);
        }
      });
    });

    if (mbLegend) {
      const baseChip = mbLegend.querySelector('[data-series="base"]');
      if (baseChip) baseChip.classList.toggle('is-on', mbVisible.base && !isDelta);
    }
    updateMbReadout();
  }

  function animateSlopeDraw() {
    const svg = document.querySelector('#chart-ood-slope svg');
    if (!svg) return;
    svg.querySelectorAll('.slope-line').forEach((ln, idx) => {
      const len = ln.getTotalLength ? ln.getTotalLength() : 320;
      const isDash = ln.dataset.dash === '1';
      ln.style.transition = 'none';
      ln.style.strokeDasharray = isDash ? `${len} ${len}` : `${len}`;
      ln.style.strokeDashoffset = `${len}`;
      void ln.getBoundingClientRect();
      requestAnimationFrame(() => {
        ln.style.transition = `stroke-dashoffset 780ms cubic-bezier(0.22, 1, 0.36, 1) ${idx * 130}ms, opacity 180ms ease`;
        ln.style.strokeDashoffset = '0';
        if (isDash) {
          setTimeout(() => { ln.style.strokeDasharray = '6 4'; }, 820 + idx * 130);
        }
      });
    });
    svg.querySelectorAll('.slope-end').forEach((el) => {
      el.style.opacity = '0';
      void el.getBoundingClientRect();
      requestAnimationFrame(() => { el.style.opacity = '1'; });
    });
  }

  if (mbPanel) {
    const tabs = mbPanel.querySelectorAll('.chart-tab');
    tabs.forEach((tab) => {
      tab.addEventListener('click', () => {
        mbTab = tab.dataset.tab;
        tabs.forEach((t) => t.classList.toggle('is-active', t === tab));
        const isSlope = mbTab === 'mb-slope';
        mbBarWrap.style.display = isSlope ? 'none' : 'block';
        mbSlopeWrap.style.display = isSlope ? 'block' : 'none';
        if (mbModeSwitch) mbModeSwitch.style.visibility = isSlope ? 'hidden' : 'visible';
        if (isSlope) animateSlopeDraw();
        else renderMbBars(true);
      });
    });

    if (mbModeSwitch) {
      mbModeSwitch.querySelectorAll('.mb-mode-btn').forEach((btn) => {
        btn.addEventListener('click', () => {
          const next = btn.dataset.mbMetric;
          if (next === mbMetric) return;
          mbMetric = next;
          mbModeSwitch.querySelectorAll('.mb-mode-btn').forEach((b) => b.classList.toggle('is-active', b === btn));
          morphMbValues();
        });
      });
    }

    if (mbLegend) {
      mbLegend.querySelectorAll('.legend-chip').forEach((chip) => {
        const key = chip.dataset.series;
        chip.addEventListener('click', () => {
          if (mbMetric === 'delta' && key === 'base') return;
          const activeCount = Object.values(mbVisible).filter(Boolean).length;
          if (mbVisible[key] && activeCount <= 1) return;
          mbVisible[key] = !mbVisible[key];
          chip.classList.toggle('is-on', mbVisible[key]);
          morphMbValues();
        });
        chip.addEventListener('mouseenter', () => {
          if (mbVisible[key]) setMbSpotlight(key, null);
        });
        chip.addEventListener('mouseleave', () => setMbSpotlight(null, null));
      });
    }

    if (mbTable) {
      mbTable.querySelectorAll('tbody tr[data-series]').forEach((tr) => {
        tr.addEventListener('mouseenter', () => setMbSpotlight(tr.dataset.series, null));
        tr.addEventListener('mouseleave', () => setMbSpotlight(null, null));
      });
      mbTable.querySelectorAll('td[data-bench], th[data-bench]').forEach((cell) => {
        cell.addEventListener('mouseenter', () => {
          const bId = cell.dataset.bench;
          const tr = cell.closest('tr[data-series]');
          setMbSpotlight(tr ? tr.dataset.series : null, bId);
        });
        cell.addEventListener('mouseleave', () => setMbSpotlight(null, null));
      });
    }

    let mbHasEntered = false;
    renderMbBars(false);
    const mbObs = new IntersectionObserver((entries) => {
      entries.forEach((en) => {
        if (en.isIntersecting && !mbHasEntered) {
          mbHasEntered = true;
          if (mbTab !== 'mb-slope') renderMbBars(true);
          mbObs.unobserve(mbPanel);
        }
      });
    }, { threshold: 0.15 });
    mbObs.observe(mbPanel);
  }

  /* ------------------------------------------------------------------------
     9. Interactive SVG Scaling Curves (Exact Figure 4a & Figure 4b Data)
     ------------------------------------------------------------------------ */
  function buildSmoothPath(pts) {
    if (pts.length < 2) return '';
    if (pts.length === 2) return `M ${pts[0][0].toFixed(1)},${pts[0][1].toFixed(1)} L ${pts[1][0].toFixed(1)},${pts[1][1].toFixed(1)}`;
    // Fritsch-Carlson monotone cubic spline
    const n = pts.length;
    const dx = [], dy = [], sec = [];
    for (let i = 0; i < n - 1; i++) {
      dx.push(pts[i + 1][0] - pts[i][0]);
      dy.push(pts[i + 1][1] - pts[i][1]);
      sec.push(Math.abs(dx[i]) > 1e-6 ? dy[i] / dx[i] : 0);
    }
    const m = new Array(n).fill(0);
    m[0] = sec[0];
    m[n - 1] = sec[n - 2];
    for (let i = 1; i < n - 1; i++) {
      if (sec[i - 1] * sec[i] <= 0) m[i] = 0;
      else {
        const w1 = 2 * dx[i] + dx[i - 1];
        const w2 = dx[i] + 2 * dx[i - 1];
        m[i] = (w1 + w2) / (w1 / sec[i - 1] + w2 / sec[i]);
      }
    }
    for (let i = 0; i < n - 1; i++) {
      if (Math.abs(sec[i]) < 1e-6) {
        m[i] = 0;
        m[i + 1] = 0;
      } else {
        const a = m[i] / sec[i];
        const b = m[i + 1] / sec[i];
        const s = a * a + b * b;
        if (s > 9) {
          const t = 3 / Math.sqrt(s);
          m[i] = t * a * sec[i];
          m[i + 1] = t * b * sec[i];
        }
      }
    }
    let d = `M ${pts[0][0].toFixed(1)},${pts[0][1].toFixed(1)}`;
    for (let i = 0; i < n - 1; i++) {
      const h = dx[i] / 3;
      const c1x = pts[i][0] + h, c1y = pts[i][1] + m[i] * h;
      const c2x = pts[i + 1][0] - h, c2y = pts[i + 1][1] - m[i + 1] * h;
      d += ` C ${c1x.toFixed(1)},${c1y.toFixed(1)} ${c2x.toFixed(1)},${c2y.toFixed(1)} ${pts[i + 1][0].toFixed(1)},${pts[i + 1][1].toFixed(1)}`;
    }
    return d;
  }

  function renderLineChart(containerId, series, opts) {
    const host = document.getElementById(containerId);
    if (!host) return;
    const W = 840, H = 316;
    const pl = 48, pr = 152, pt = 22, pb = 42;
    const pw = W - pl - pr, ph = H - pt - pb;
    const xMax = 444, yMax = 96;
    const sx = (v) => pl + (v / xMax) * pw;
    const sy = (v) => pt + (1 - v / yMax) * ph;

    // Resolve endpoint label y positions so zero right-edge labels ever overlap
    const endLabels = series.map((s, idx) => {
      const last = s.data[s.data.length - 1];
      return { idx, s, last, lx: sx(last[0]), y: sy(last[1]) };
    });
    endLabels.sort((a, b) => a.y - b.y);
    const minGap = 15;
    for (let i = 1; i < endLabels.length; i++) {
      if (endLabels[i].y - endLabels[i - 1].y < minGap) {
        endLabels[i].y = endLabels[i - 1].y + minGap;
      }
    }
    const labelYByIdx = {};
    endLabels.forEach((e) => { labelYByIdx[e.idx] = e.y; });

    let svg = `<svg class="curve-svg" viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">`;
    [0, 20, 40, 60, 80].forEach((yt) => {
      const y = sy(yt);
      svg += `<line x1="${pl}" y1="${y.toFixed(1)}" x2="${pl + pw}" y2="${y.toFixed(1)}" stroke="${yt === 0 ? '#ccc8ba' : '#dedbd0'}" stroke-width="${yt === 0 ? 1.4 : 1}" ${yt > 0 ? 'stroke-dasharray="3 3"' : ''}/>`;
      svg += `<text x="${pl - 10}" y="${(y + 4).toFixed(1)}" text-anchor="end" fill="#6b6b62" font-family="JetBrains Mono, monospace" font-size="11">${yt}%</text>`;
    });
    [0, 100, 200, 300, 400, 436].forEach((xt) => {
      const x = sx(xt);
      svg += `<text x="${x.toFixed(1)}" y="${(pt + ph + 18).toFixed(1)}" text-anchor="middle" fill="#6b6b62" font-family="JetBrains Mono, monospace" font-size="11">${xt}</text>`;
    });
    svg += `<text x="${(pl + pw / 2).toFixed(1)}" y="${H - 4}" text-anchor="middle" fill="#6b6b62" font-size="12">RL Training Step</text>`;

    if (opts && opts.showMilestones) {
      const xExp = sx(193), xRb = sx(313);
      svg += `<line x1="${xExp.toFixed(1)}" y1="${pt}" x2="${xExp.toFixed(1)}" y2="${pt + ph}" stroke="#ccc8ba" stroke-width="1" stroke-dasharray="2 4"/>`;
      svg += `<text x="${(xExp + 4).toFixed(1)}" y="${pt + 11}" fill="#6b6b62" font-family="JetBrains Mono, monospace" font-size="10">s193 · Pool 58→186</text>`;
      svg += `<line x1="${xRb.toFixed(1)}" y1="${pt}" x2="${xRb.toFixed(1)}" y2="${pt + ph}" stroke="#bfd4f5" stroke-width="1" stroke-dasharray="2 4"/>`;
      svg += `<text x="${(xRb + 4).toFixed(1)}" y="${pt + 11}" fill="#1565d8" font-family="JetBrains Mono, monospace" font-size="10">s313 · robot_sdk</text>`;
    }

    series.forEach((s, idx) => {
      const pxPts = s.data.map(([step, val]) => [sx(step), sy(val)]);
      const d = buildSmoothPath(pxPts);
      const last = s.data[s.data.length - 1];
      const lx = sx(last[0]);
      const ly = labelYByIdx[idx];
      svg += `<g class="curve-series" data-sidx="${idx}">`;
      svg += `<path class="curve-path" data-dash="${s.dashed ? '1' : '0'}" d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.width || 2.4}" stroke-linecap="round" ${s.dashed ? 'stroke-dasharray="7 5"' : ''}/>`;
      s.data.forEach(([step, val], i) => {
        const [cx, cy] = pxPts[i];
        const isEnd = i === 0 || i === s.data.length - 1;
        svg += `<circle class="curve-dot" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${isEnd ? 4.4 : 3.2}" fill="${s.color}" stroke="#fbfaf6" stroke-width="1.5" data-tip-title="${s.name} · ${val.toFixed(1)}%" data-tip-body="Step ${step} · ${s.note}"/>`;
      });
      svg += `<text x="${(lx + 10).toFixed(1)}" y="${(ly + 4).toFixed(1)}" fill="${s.color}" font-family="JetBrains Mono, monospace" font-size="11.5" font-weight="600">${last[1].toFixed(1)}% <tspan fill="#3d3e38" font-family="DM Sans, sans-serif" font-weight="600">${s.short}</tspan></text>`;
      svg += `</g>`;
    });

    svg += '</svg>';
    host.innerHTML = svg;
    bindTips(host);

    const svgEl = host.querySelector('svg');
    const pane = host.closest('.tab-pane');
    const legendRow = pane ? pane.querySelector('.legend-row') : null;
    const vis = series.map(() => true);

    const setSpot = (idx) => {
      if (!svgEl) return;
      if (idx === null) {
        svgEl.classList.remove('has-spot');
        svgEl.querySelectorAll('.curve-series').forEach((g) => g.classList.remove('is-spot'));
        if (legendRow) legendRow.querySelectorAll('.curve-legend-btn').forEach((b) => b.classList.remove('is-spot'));
      } else {
        svgEl.classList.add('has-spot');
        svgEl.querySelectorAll('.curve-series').forEach((g) => g.classList.toggle('is-spot', Number(g.dataset.sidx) === idx));
        if (legendRow) legendRow.querySelectorAll('.curve-legend-btn').forEach((b) => b.classList.toggle('is-spot', Number(b.dataset.sidx) === idx));
      }
    };

    const animateDraw = () => {
      if (!svgEl) return;
      svgEl.querySelectorAll('.curve-path').forEach((p, idx) => {
        const len = p.getTotalLength ? p.getTotalLength() : 650;
        const isDash = p.dataset.dash === '1';
        p.style.transition = 'none';
        p.style.strokeDasharray = isDash ? `${len} ${len}` : `${len}`;
        p.style.strokeDashoffset = `${len}`;
        void p.getBoundingClientRect();
        requestAnimationFrame(() => {
          p.style.transition = `stroke-dashoffset 820ms cubic-bezier(0.22, 1, 0.36, 1) ${idx * 85}ms, stroke-width 150ms ease`;
          p.style.strokeDashoffset = '0';
          if (isDash) setTimeout(() => { p.style.strokeDasharray = '7 5'; }, 860 + idx * 85);
        });
      });
    };
    host._animateDraw = animateDraw;

    if (svgEl) {
      svgEl.querySelectorAll('.curve-series').forEach((g) => {
        const idx = Number(g.dataset.sidx);
        g.addEventListener('mouseenter', () => { if (vis[idx]) setSpot(idx); });
        g.addEventListener('mouseleave', () => setSpot(null));
      });
    }

    if (legendRow) {
      legendRow.innerHTML = '';
      series.forEach((s, idx) => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'curve-legend-btn is-on';
        btn.dataset.sidx = String(idx);
        const sw = s.dashed
          ? `<i class="swatch-dash" style="border-color:${s.color};"></i>`
          : `<i class="swatch-line" style="background:${s.color};"></i>`;
        btn.innerHTML = `${sw}${s.name}`;
        btn.addEventListener('mouseenter', () => { if (vis[idx]) setSpot(idx); });
        btn.addEventListener('mouseleave', () => setSpot(null));
        btn.addEventListener('click', () => {
          const onCount = vis.filter(Boolean).length;
          if (vis[idx] && onCount <= 1) return;
          vis[idx] = !vis[idx];
          btn.classList.toggle('is-on', vis[idx]);
          const g = svgEl.querySelector(`.curve-series[data-sidx="${idx}"]`);
          if (g) g.classList.toggle('is-hidden', !vis[idx]);
          if (!vis[idx]) setSpot(null);
        });
        legendRow.appendChild(btn);
      });
    }

    const obs = new IntersectionObserver((entries) => {
      entries.forEach((en) => {
        if (en.isIntersecting) {
          animateDraw();
          obs.unobserve(host);
        }
      });
    }, { threshold: 0.15 });
    obs.observe(host);
  }

  // Figure 4(a) Exact Held-Out OOD Curves
  renderLineChart(
    'chart-ood-scaling',
    [
      {
        name: 'LIBERO-Pro (200 OOD)',
        short: 'LIBERO-Pro',
        color: '#3b8047',
        width: 2.8,
        dy: -5,
        note: '200 unseen perturbed tasks across 5 axes',
        data: [[0, 8.8], [40, 33.9], [80, 54.2], [120, 73.0], [180, 78.1], [220, 81.5], [264, 81.3], [294, 81.5], [436, 82.2]],
      },
      {
        name: 'RoboTwin 2.0 (10-task OOD)',
        short: 'RoboTwin OOD',
        color: '#1565d8',
        width: 2.4,
        dy: 7,
        note: '10-task pre-expansion RoboTwin 2.0 holdout',
        data: [[0, 14.4], [120, 25.0], [180, 32.1], [234, 63.7], [244, 60.0], [254, 63.7], [274, 57.5], [284, 56.2], [294, 70.0], [324, 67.5], [352, 75.9], [362, 80.0], [372, 78.7], [436, 81.2]],
      },
      {
        name: 'VLABench (Zero-Shot)',
        short: 'VLABench',
        color: '#7c689e',
        width: 2.3,
        dashed: true,
        dy: 4,
        note: 'Unseen simulator · 5 official tracks (50 tasks)',
        data: [[0, 24.0], [265, 71.1], [380, 71.2], [436, 76.0]],
      },
      {
        name: 'LIBERO-10 (Long OOD)',
        short: 'LIBERO-10',
        color: '#2e8b82',
        width: 2.3,
        dy: 4,
        note: '10 held-out long-horizon tasks',
        data: [[0, 1.3], [120, 22.5], [180, 36.2], [234, 47.5], [244, 47.4], [254, 53.8], [274, 56.2], [284, 57.5], [294, 47.5], [324, 56.2], [352, 61.2], [362, 63.8], [372, 65.0], [436, 68.0]],
      },
    ],
    { showMilestones: true }
  );

  // Figure 4(b) Exact 5-Harness Scaling Curves
  renderLineChart(
    'chart-harness-scaling',
    [
      {
        name: 'Codex',
        short: 'codex',
        color: '#3b8047',
        width: 2.6,
        dy: -5,
        note: 'Full-Bench eval (+74.9 pp over Base)',
        data: [[0, 11.2], [120, 47.0], [180, 53.4], [380, 78.0], [436, 86.1]],
      },
      {
        name: 'Kimi Code',
        short: 'kimi_code',
        color: '#1565d8',
        width: 2.4,
        dy: 6,
        note: 'Full-Bench eval (+75.1 pp over Base)',
        data: [[0, 9.5], [120, 43.9], [180, 54.7], [380, 80.4], [436, 84.6]],
      },
      {
        name: 'DeepSeek Harness',
        short: 'deepseek',
        color: '#7c689e',
        width: 2.2,
        dy: -4,
        note: 'Full-Bench eval (+63.3 pp over Base)',
        data: [[0, 14.2], [120, 40.6], [180, 47.2], [380, 76.2], [436, 77.5]],
      },
      {
        name: 'Pi',
        short: 'pi',
        color: '#c28e3a',
        width: 2.2,
        dy: 2,
        note: 'Full-Bench eval (+66.0 pp over Base)',
        data: [[0, 9.5], [120, 34.8], [180, 44.3], [380, 69.3], [436, 75.5]],
      },
      {
        name: 'OpenCode',
        short: 'opencode',
        color: '#c86d51',
        width: 2.2,
        dy: 12,
        note: 'Full-Bench eval (+63.1 pp over Base)',
        data: [[0, 11.8], [120, 45.3], [180, 53.4], [380, 83.8], [436, 74.9]],
      },
    ],
    { showMilestones: false }
  );

  /* ------------------------------------------------------------------------
     10. Interactive OOD Robustness Slope Chart (LIBERO -> LIBERO-Pro)
     ------------------------------------------------------------------------ */
  const slopeHost = document.getElementById('chart-ood-slope');
  if (slopeHost) {
    const W = 780, H = 260;
    const x1 = 128, x2 = 408, pt = 28, pb = 38, ph = H - pt - pb;
    const sy = (v) => pt + (1 - (v - 40) / 65) * ph; // 40% to 105%
    const models = [
      { name: 'π₀.₅ (Specialist VLA)', a: 96.9, b: 53.0, color: '#a3a399', dash: true, w: 2.1, delta: '−43.9 pp' },
      { name: 'PEAR (Minimalist RL)', a: 72.0, b: 61.5, color: '#6e8fad', dash: false, w: 2.2, delta: '−10.5 pp' },
      { name: 'η₀-RL (Ours)', a: 87.0, b: 82.2, color: '#3b8047', dash: false, w: 3.4, delta: '−4.8 pp', bold: true },
    ];
    let svg = `<svg class="curve-svg slope-svg" viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">`;
    [50, 75, 100].forEach((yt) => {
      const y = sy(yt);
      svg += `<line x1="${x1 - 24}" y1="${y.toFixed(1)}" x2="${x2 + 24}" y2="${y.toFixed(1)}" stroke="#e7e4d8" stroke-width="1" stroke-dasharray="3 3"/>`;
    });
    svg += `<line x1="${x1}" y1="${pt}" x2="${x1}" y2="${pt + ph}" stroke="#ccc8ba" stroke-width="1.3"/>`;
    svg += `<line x1="${x2}" y1="${pt}" x2="${x2}" y2="${pt + ph}" stroke="#ccc8ba" stroke-width="1.3"/>`;
    svg += `<text x="${x1}" y="${H - 10}" text-anchor="middle" fill="#1c1d1a" font-size="13" font-weight="700">LIBERO (Standard)</text>`;
    svg += `<text x="${x2}" y="${H - 10}" text-anchor="middle" fill="#1c1d1a" font-size="13" font-weight="700">LIBERO-Pro (200 OOD)</text>`;

    models.forEach((m) => {
      const ya = sy(m.a), yb = sy(m.b);
      svg += `<g class="slope-group">`;
      svg += `<line class="slope-line" data-dash="${m.dash ? '1' : '0'}" x1="${x1}" y1="${ya.toFixed(1)}" x2="${x2}" y2="${yb.toFixed(1)}" stroke="${m.color}" stroke-width="${m.w}" ${m.dash ? 'stroke-dasharray="6 4"' : ''} stroke-linecap="round"/>`;
      svg += `<circle cx="${x1}" cy="${ya.toFixed(1)}" r="${m.bold ? 5.2 : 4.2}" fill="${m.color}" stroke="#fbfaf6" stroke-width="1.6" data-tip-title="${m.name}" data-tip-body="LIBERO: ${m.a}% → LIBERO-Pro: ${m.b}% (${m.delta})"/>`;
      svg += `<circle class="slope-end" cx="${x2}" cy="${yb.toFixed(1)}" r="${m.bold ? 5.2 : 4.2}" fill="${m.color}" stroke="#fbfaf6" stroke-width="1.6" data-tip-title="${m.name}" data-tip-body="LIBERO: ${m.a}% → LIBERO-Pro: ${m.b}% (${m.delta})"/>`;
      svg += `<text x="${x1 - 14}" y="${(ya + 4).toFixed(1)}" text-anchor="end" fill="${m.bold ? '#2a5f34' : '#6b6b62'}" font-family="JetBrains Mono, monospace" font-size="${m.bold ? 13 : 12}" font-weight="${m.bold ? 700 : 500}">${m.a.toFixed(1)}%</text>`;
      const labelSvg = m.bold
        ? `<tspan font-family="STIX Two Text, STIXGeneral, Times New Roman, Georgia, serif" font-style="italic" font-weight="700">η</tspan><tspan font-family="STIX Two Text, STIXGeneral, Times New Roman, Georgia, serif" dx="-0.8" dy="2.2" font-size="8.8" font-weight="700">0</tspan><tspan font-family="STIX Two Text, STIXGeneral, Times New Roman, Georgia, serif" dx="-0.3" dy="-2.2">-</tspan><tspan dx="-0.5" font-family="DM Sans, sans-serif" font-weight="700">RL (Ours)</tspan>`
        : m.name.startsWith('π')
          ? `<tspan font-family="STIX Two Text, STIXGeneral, Times New Roman, Georgia, serif" font-style="italic" font-weight="500">π</tspan><tspan dy="2.5" font-size="9">0.5</tspan><tspan dy="-2.5" font-family="DM Sans, sans-serif" font-weight="500"> (Specialist VLA)</tspan>`
          : `<tspan font-family="DM Sans, sans-serif" font-weight="500">${m.name}</tspan>`;
      svg += `<text class="slope-end" x="${x2 + 14}" y="${(yb + 4).toFixed(1)}" text-anchor="start" fill="${m.bold ? '#2a5f34' : '#3d3e38'}" font-family="JetBrains Mono, monospace" font-size="${m.bold ? 13 : 12}" font-weight="${m.bold ? 700 : 500}">${m.b.toFixed(1)}% ${labelSvg} <tspan fill="${m.bold ? '#3b8047' : '#6b6b62'}">(${m.delta})</tspan></text>`;
      svg += `</g>`;
    });
    svg += '</svg>';
    slopeHost.innerHTML = svg;
    const slopeSvgEl = slopeHost.querySelector('svg');
    if (slopeSvgEl) {
      slopeSvgEl.querySelectorAll('.slope-group').forEach((g) => {
        g.addEventListener('mouseenter', () => {
          slopeSvgEl.classList.add('has-spot');
          slopeSvgEl.querySelectorAll('.slope-group').forEach((o) => o.classList.toggle('is-spot', o === g));
        });
        g.addEventListener('mouseleave', () => {
          slopeSvgEl.classList.remove('has-spot');
          slopeSvgEl.querySelectorAll('.slope-group').forEach((o) => o.classList.remove('is-spot'));
        });
      });
    }
    bindTips(slopeHost);
  }

  /* ------------------------------------------------------------------------
     11. BibTeX One-Click Copy
     ------------------------------------------------------------------------ */
  const copyBtn = document.getElementById('copy-bibtex');
  const bibPre = document.getElementById('bibtex-code');
  if (copyBtn && bibPre) {
    copyBtn.addEventListener('click', () => {
      navigator.clipboard.writeText(bibPre.textContent.trim()).then(() => {
        copyBtn.textContent = 'Copied';
        copyBtn.classList.add('is-copied');
        setTimeout(() => {
          copyBtn.textContent = 'Copy BibTeX';
          copyBtn.classList.remove('is-copied');
        }, 1800);
      });
    });
  }

  // Bind all static tooltips on load
  bindTips(document);
})();
