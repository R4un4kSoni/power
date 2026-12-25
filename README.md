# Limitless — Gesture Power Lab

**Still in Development, For now hand Gesture might not work(i am trying to update it)**

A browser-based JJK gesture prototype: show a hand sign to the camera and trigger a cursed technique effect. Everything runs locally in your browser — no video is uploaded or recorded.

**Live:** https://r4un4ksoni.github.io/power/

## Screenshots

| Camera / effect view | Gesture guide |
| --- | --- |
| ![Camera and effect preview](screenshots/preview.svg) | ![Gesture guide preview](screenshots/guide.svg) |

> Screenshots are illustrative previews of the UI (not live camera captures).

## How to use the website

1. **Open the site** on a secure origin: https://r4un4ksoni.github.io/power/ (or `localhost`). Browsers only allow camera access over HTTPS/localhost.
2. **Enable the camera**: click **Enable camera** (top-right) and allow the browser camera permission.
3. **Position yourself**: keep your hand in frame with good lighting. The status bar shows `NO HAND` / `1 HAND DETECTED` / `2 HANDS DETECTED`.
4. **Show a gesture**: hold a gesture steady for a moment to activate its technique. The active gesture name appears in the bottom status area.
5. **Control the effect**: move your hand to move the effect, tilt to rotate it, and move closer/farther to scale it.
6. **Release**: make a fist to release/return to standby.
7. **Open the guide**: click **Guide** (top-left) to see the full gesture list. Close it with the **Close** button or `Esc`.
8. **Stop the camera**: click **Stop** (top-right). No video is recorded or sent anywhere.

## Gestures

| Gesture | Technique |
| --- | --- |
| Open palm | Gojo — Cursed Technique Lapse: Blue |
| Pinch | Gojo — Blue condensed core |
| Two fingers | Gojo — Cursed Technique Reversal: Red |
| Both open palms | Gojo — Hollow Purple |
| Open palm + fist | Gojo — Unlimited Void |
| Horns (index + pinky) | Sukuna — Malevolent Shrine |
| Finger gun | Yuji — Divergent Fist |
| Thumbs up | Megumi — Ten Shadows |
| Three fingers | Nanami — Ratio Technique (7:3) |
| Pinky up | Nobara — Straw Doll Resonance |
| Point | Inumaki — Cursed Speech |
| Two fingers + point | Jogo — Disaster Flames |
| Both hands pinching | Mahito — Idle Transfiguration |
| Both fists | Hakari — Jackpot |
| Thumb + fist | Todo — Boogie Woogie |
| Both thumbs up | Yuta — Rika |
| Point + pinky | Choso — Piercing Blood |
| Two fingers + fist | Maki — Heavenly Restriction |
| Fist | Release / standby |

**These Gesture are not fixed, can be removed in the future**

## Files

- `index.html` — page structure (camera view, FX layers, controls, guide).
- `css/style.css` — UI and effect styling.
- `js/app.js` — CPU MediaPipe `HandLandmarker` gesture engine, smoothing, and effect control.
- `main.py` — Python desktop version of the same detector (`pip install opencv-python mediapipe`, then `python main.py`).
- `serve_local.py` — optional local HTTPS server for phone testing (`python serve_local.py`); auto-generates a self-signed certificate.
- `screenshots/` — README preview images.
- `.nojekyll` — tells GitHub Pages to serve static files as-is.

## Deploying

GitHub Pages is configured from the `main` branch root. Pushing to `main` updates https://r4un4ksoni.github.io/power/ automatically.

Fan-made local prototype inspired by *Jujutsu Kaisen & Anime*.

This web is still in under development, if you find any bug please report that on **r91128577@gmail.com** this E-mail

hand gesture tracking is not working well

## Working

currently working on **animations**, and soon will be added on the site so you can enjoy different powers with a cool looking animation not just a simple ball

## AI help

Built with help from **OpenCode (opencode.ai)**, using the **Big Pickle** AI model.
AI help me to build the structure of this site 
