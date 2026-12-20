# sctk-adwaita

GPU Monitor uses the upstream 0.10.1 frame code, which matches winit 0.30 and Smithay Client Toolkit 0.19. The title renderer comes from sctk-adwaita 0.11.1 through the VM Remote Console backport. The `ab_glyph` feature name selected by winit enables Skrifa 0.49, the same font parser as egui. This keeps the Wayland title bar and removes the unmaintained `ttf-parser` dependency. [Upstream renderer](https://github.com/PolyMeilex/sctk-adwaita/pull/91) · [RustSec advisory](https://rustsec.org/advisories/RUSTSEC-2026-0192.html)

Remove the override when the winit and eframe versions used here support the upstream Skrifa renderer. The frame code is licensed under [MIT](LICENSE). The bundled Cantarell fallback font is licensed under the [SIL Open Font License 1.1](Cantarell-OFL.txt).
