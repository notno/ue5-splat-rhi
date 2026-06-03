# SplatRHI

A custom Unreal Engine 5 renderer for 3D Gaussian splats, with a particle system that simulates them. It is built at the RHI level (Unreal's lowest rendering layer) rather than through Niagara, so the whole draw path is direct code.

The same pipeline serves two cases: a fixed imported scan, and a live simulation whose splats change every frame. A flag in the code chooses which, and everything after that point (projection, sorting, compositing) is shared.

This is a solo research project, built and tested on Unreal Engine 5.7. A detailed architecture and methodology walkthrough is on my blog: http://blog.nathanrosquist.com/

## Layout

- `Source/SplatRHI/` — runtime module: scene proxy, vertex factory, view extension, the compute pipeline, and the particle simulation (reaction-diffusion growth, SDF affectors, capture conforming).
- `Source/SplatRHIEditor/` — editor module: the in-editor control panel and the PLY (splat capture) import factory.
- `Shaders/Private/` — HLSL compute and composite shaders for projection, culling, sorting, tiling, and the simulation steps.

## Renderer pipeline

Each frame, a chain of compute shaders:

1. Projects the splats to screen.
2. Culls the ones that do not contribute.
3. Sorts all splats by depth in a single global GPU radix pass. One key packs tile and depth together, so there is no per-tile cap and dense regions do not drop splats.
4. Composites them into the image.

It connects through the normal rendering interfaces (a custom vertex factory, scene proxy, and view extension), so the splats are occluded by scene geometry and pick up post-processing.

## Color modes

`r.SplatRHI.RenderMode` selects how splats reach the final image:

- **1, format-faithful:** composites the splats after the engine's tone mapping, in their captured color space, so an imported scan matches a standard splat viewer.
- **0, engine-integrated:** draws the splats inside the scene through the engine's color pipeline, so they pick up its exposure, tone mapping, and grading.

Neither mode lights the splats from the scene yet; both show the color baked into the capture.

## Building

Drop the plugin into the `Plugins/` folder of a UE 5.7 project, regenerate project files, and build the editor target.

## Status

Research code, not a packaged product. The renderer, both color modes, the particle system, and an offline 4K path through Movie Render Queue all work. Lighting the splats from the scene is the main piece still ahead.

## License

MIT. See [LICENSE](LICENSE).
