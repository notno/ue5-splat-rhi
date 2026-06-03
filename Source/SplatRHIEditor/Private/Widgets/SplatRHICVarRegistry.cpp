// Copyright Epic Games, Inc. All Rights Reserved.

#include "Widgets/SplatRHICVarRegistry.h"

#include "HAL/IConsoleManager.h"

#define LOCTEXT_NAMESPACE "SplatRHIEditor"

namespace SplatRHIEditor::Registry
{
    // ----------------------------------------------------------------------
    // Override table — the wiki's knob card translated to C++.
    //
    // The four `bIsSwitch` rows are the "set once to engage the path" gates
    // from the Fade-and-Conform knob reference. The seven other `bHeadline`
    // rows are the wiki's "Knobs — what you actually turn" table; ranges
    // come from sensible 5x–10x reach around the documented defaults so the
    // slider has somewhere useful to go.
    //
    // Everything outside this table still appears in the panel — it falls
    // through to auto-discovery in `BuildRegistry` and lands under its
    // declared category with a generic spinner widget.
    // ----------------------------------------------------------------------

    static TArray<FOverride> BuildOverrideTable()
    {
        TArray<FOverride> T;

        // Predicate: master CVar's current int value is in the activating set.
        // Used by FOverride::IsEnabled (CONTEXT.md "Mode-dependent rows"). Missing
        // master -> default true (don't accidentally hide rows during boot races).
        auto WhenInt = [](const TCHAR* MasterName,
                          std::initializer_list<int32> ActivatingValues) -> TFunction<bool()>
        {
            FString N(MasterName);
            TArray<int32> Vs(ActivatingValues);
            return [N = MoveTemp(N), Vs = MoveTemp(Vs)]() -> bool
            {
                if (IConsoleVariable* M = IConsoleManager::Get().FindConsoleVariable(*N))
                {
                    return Vs.Contains(M->GetInt());
                }
                return true;
            };
        };

        auto Combo = [](const TCHAR* Name,
                        ECategory Cat,
                        FText Display,
                        std::initializer_list<FText> Labels) -> FOverride
        {
            FOverride O;
            O.CVarName = Name;
            O.Category = Cat;
            O.DisplayName = MoveTemp(Display);
            O.Widget = EWidgetKind::IntCombo;
            O.EnumLabels = TArray<FText>(Labels);
            return O;
        };

        // ----- Headline switches (the path gates) -----
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.SphereUnionTest");
            O.DisplayName = LOCTEXT("SwSphereUnion", "Sphere union: bake");
            O.Category = ECategory::SphereUnion;
            O.Widget = EWidgetKind::Checkbox;
            O.bHeadline = true;
            O.bIsSwitch = true;
            O.SwitchEngagedText = LOCTEXT("SwSphereUnionEng",
                "Bakes the berry volume into a 3D SDF (SDFSource 2). Concavity-preserving.");
            T.Add(MoveTemp(O));
        }
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.SDFBake.Rebake");  // an IConsoleCommand, not a CVar
            O.DisplayName = LOCTEXT("BtnRebake", "Rebake SDF volume");
            O.Category = ECategory::SphereUnion;
            O.Widget = EWidgetKind::Button;
            O.IsEnabled = WhenInt(TEXT("r.SplatRHI.SphereUnionTest"), {1});  // only meaningful while baking
            O.Description = LOCTEXT("BtnRebakeDesc",
                "Force the sphere-union SDF volume to re-bake now. The bake is cached by fingerprint, "
                "so identical inputs never re-bake on their own; this drops the cache and recreates the "
                "static-asset proxies, so each re-bakes (also reallocates for a Volume res / Bevel change). "
                "Costs a full re-bake (~seconds on a heavy asset) + CPU decimation/BVH, same as a PIE entry.");
            T.Add(MoveTemp(O));
        }
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.SDFUnion");
            O.DisplayName = LOCTEXT("SwSDFUnion", "Sphere union: smin with skeleton");
            O.Category = ECategory::SphereUnion;
            O.Widget = EWidgetKind::Checkbox;
            O.bHeadline = true;
            O.bIsSwitch = true;
            O.SwitchEngagedText = LOCTEXT("SwSDFUnionEng",
                "Engages smin(berry volume, growing skeleton). Routes through SDFSource 3.");
            T.Add(MoveTemp(O));
        }
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.GatedProjection");
            O.DisplayName = LOCTEXT("SwGatedProj", "Surface march: led by growth front");
            O.Category = ECategory::Growth;
            O.Widget = EWidgetKind::Checkbox;
            O.bHeadline = true;
            O.bIsSwitch = true;
            O.SwitchEngagedText = LOCTEXT("SwGatedProjEng",
                "Off = every splat marches to the surface immediately on spawn (global bloom-and-conform). "
                "On = each splat stays parked at its captured home position until the growing skeleton "
                "reaches it, then releases onto the surface — the bloom follows the branches like a wave. "
                "Pair with Surface march timing curve p to shape the release timing.");
            T.Add(MoveTemp(O));
        }
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.FalloffGatedRepulsion");
            O.DisplayName = LOCTEXT("SwFalloffGatedRepulsion", "Falloff-gated Lomas repulsion");
            O.Category = ECategory::Growth;
            O.Widget = EWidgetKind::Checkbox;
            O.bHeadline = true;
            O.bIsSwitch = true;
            O.SwitchEngagedText = LOCTEXT("SwFalloffGatedRepulsionEng",
                "Unifies FadeConform: Gated Projection + Branch Coverage: every splat runs the cell sweep + Newton, scaled by the same smin-band falloff Gated Projection uses for its lerp t.");
            T.Add(MoveTemp(O));
        }
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.ConvexHullTest_PromoteStaticSplats");
            O.DisplayName = LOCTEXT("SwPromote", "Promote static asset into sim");
            O.Category = ECategory::Growth;
            O.Widget = EWidgetKind::Checkbox;
            O.bHeadline = true;
            O.bIsSwitch = true;
            O.SwitchEngagedText = LOCTEXT("SwPromoteEng",
                "Joins the static-PLY proxy to the sim Snapshot so RepulsionCS + projection run on it.");
            T.Add(MoveTemp(O));
        }

        // ----- Headline knobs (continuous tuning) -----
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.SphereUnion_ConstantRadius");
            O.DisplayName = LOCTEXT("KnConstantRadius", "Constant radius (× PLY size)");
            O.Category = ECategory::SphereUnion;
            O.Widget = EWidgetKind::FloatSlider;
            O.MinValue = 0.0f;  O.MaxValue = 0.2f;
            O.Description = LOCTEXT("KnConstantRadiusDesc",
                "Up = bigger spheres in the union; down = smaller. Radius mode 0 (uniform) only — "
                "in mode 1 the per-splat radius comes from covariance, capped by Radius max. "
                "Multiplied by the asset's bounding radius before consumption.");
            O.bHeadline = true;
            O.IsEnabled = WhenInt(TEXT("r.SplatRHI.SphereUnion_RadiusMode"), {0});
            T.Add(MoveTemp(O));
        }
        // Smooth-min K — split into three role-specific knobs (ADR-0001):
        //   • Sphere union: bevel smoothness — bake-only (auto-rebakes on change)
        //   • Joints smoothness               — live, fillets between branches and into the berry
        //   • Projection band width           — live, replaces the old kR = K · ProjBandReach
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.SphereUnion_BevelSmoothness");
            O.DisplayName = LOCTEXT("KnBevelSmoothness", "Sphere union: bevel smoothness (× PLY size)");
            O.Category = ECategory::SphereUnion;
            O.Widget = EWidgetKind::FloatSlider;
            O.MinValue = 0.0f;  O.MaxValue = 0.2f;
            O.Description = LOCTEXT("KnBevelSmoothnessDesc",
                "Up = rounder, blobbier edges in the captured PLY shape; down = sharper. "
                "Frozen into the baked SDF volume at PLY load — changing this auto-triggers a re-bake. "
                "Fraction of the asset bounding radius (× PLY size).");
            O.bHeadline = true;
            T.Add(MoveTemp(O));
        }
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.JointsSmoothness");
            O.DisplayName = LOCTEXT("KnJointsSmoothness", "Joints smoothness (× PLY size)");
            O.Category = ECategory::Growth;
            O.Widget = EWidgetKind::FloatSlider;
            O.MinValue = 0.0f;  O.MaxValue = 0.2f;
            O.Description = LOCTEXT("KnJointsSmoothnessDesc",
                "Up = wider, softer fillets where branches meet each other and where they meet the "
                "berry skin; down = sharper, more visible seams. Applied live — no re-bake. "
                "Fraction of the asset bounding radius (× PLY size).");
            O.bHeadline = true;
            T.Add(MoveTemp(O));
        }
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.ProjectionBandWidth");
            O.DisplayName = LOCTEXT("KnProjBandWidth", "Projection band width (× PLY size)");
            O.Category = ECategory::Growth;
            O.Widget = EWidgetKind::FloatSlider;
            O.MinValue = 0.0f;  O.MaxValue = 0.2f;
            O.Description = LOCTEXT("KnProjBandWidthDesc",
                "Up = wider gradient where act-4/5 splats hand off between berry skin and skeleton "
                "(more splats in transition at once); down = sharper hand-off (cleaner boundary). "
                "Fraction of the asset bounding radius (× PLY size). Replaces the old "
                "kR = SmoothMinK · ProjBandReach chain.");
            O.bHeadline = true;
            T.Add(MoveTemp(O));
        }
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.ProjFalloffExp");
            O.DisplayName = LOCTEXT("KnFalloffExp", "Surface march timing curve p");
            O.Category = ECategory::Growth;
            O.Widget = EWidgetKind::FloatSlider;
            O.MinValue = 0.1f;  O.MaxValue = 5.0f;
            O.Description = LOCTEXT("KnFalloffExpDesc",
                "Shapes when each splat begins marching toward the surface as the growth front sweeps "
                "past. Up = splats wait near their home position, then release fast as growth arrives; "
                "down = splats lift off home early, drift in gradually. Typical 0.5–3.0. Exponent p "
                "applied to the projection-band smoothstep; see Fade-and-Conform FadeConform: Gated Projection.");
            // Mode-dependent: only meaningful when the master "Surface march: led by growth front"
            // (r.SplatRHI.GatedProjection) is engaged. Hard-inert in the off state — the curve never
            // fires in act-3 immediate-conform.
            O.IsEnabled = WhenInt(TEXT("r.SplatRHI.GatedProjection"), {1});
            O.bHeadline = true;
            T.Add(MoveTemp(O));
        }
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.ConformSpeed");
            O.DisplayName = LOCTEXT("KnConformSpeed", "Surface march speed (cm/sec)");
            O.Category = ECategory::Growth;
            O.Widget = EWidgetKind::FloatSlider;
            O.MinValue = 0.0f;  O.MaxValue = 500.0f;
            O.Description = LOCTEXT("KnConformSpeedDesc",
                "How fast splats travel toward the iso-surface (berry skin / skeleton) per frame. "
                "Up = faster bloom-and-conform; down = slower, more watchable. 0 (or below) = instant snap. "
                "Caps per-frame Newton displacement on the volume + union paths.");
            O.bHeadline = true;
            T.Add(MoveTemp(O));
        }
        // (BranchSplatSigma removed in Phase 2A — superseded by Branch.BaseSize +
        // Branch.Anisotropy below, written into Scales/Rotations at activation.)
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.Branch.BaseSize");
            O.DisplayName = LOCTEXT("KnBranchBaseSize", "Branch: base size (× PLY size)");
            O.Category = ECategory::Growth;
            O.Widget = EWidgetKind::FloatSlider;
            O.MinValue = 0.0f;  O.MaxValue = 0.05f;
            O.Description = LOCTEXT("KnBranchBaseSizeDesc",
                "Up = bigger branch splats; down = smaller. Base sigma as a fraction of the asset bounding radius. Sampled at activation — changes apply only to splats activated AFTER the value moves.");
            O.bHeadline = true;
            O.SortKey = TEXT("Branch: 2a base size");
            T.Add(MoveTemp(O));
        }
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.Branch.Anisotropy");
            O.DisplayName = LOCTEXT("KnBranchAniso", "Branch: anisotropy");
            O.Category = ECategory::Growth;
            O.Widget = EWidgetKind::FloatSlider;
            O.MinValue = 1.0f;  O.MaxValue = 4.0f;
            O.Description = LOCTEXT("KnBranchAnisoDesc",
                "Up = branch splats stretch further along their tube; 1.0 = round (isotropic). Ratio of along-tangent extent to radial extent. Sampled at activation.");
            O.bHeadline = true;
            O.SortKey = TEXT("Branch: 2b anisotropy");
            T.Add(MoveTemp(O));
        }
        // Phase 2B noise jitter — perturbs already-active branch splats every frame
        // via position-keyed 3D value noise in SplatProjectCS. Defaults to off
        // (SizeJitter = TiltJitter = 0), so this is a knob to turn ON, not OFF.
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.Branch.NoiseFrequency");
            O.DisplayName = LOCTEXT("KnBranchNoiseFreq", "Branch: noise frequency");
            O.Category = ECategory::Growth;
            O.Widget = EWidgetKind::FloatSlider;
            O.MinValue = 0.0f;  O.MaxValue = 0.5f;
            O.Description = LOCTEXT("KnBranchNoiseFreqDesc",
                "Up = finer-grained noise (smaller patches); down = broader patches. Cycles per world cm of the size/tilt jitter noise field. Default 0.05 = one bump every ~20 cm.");
            O.bHeadline = true;
            O.SortKey = TEXT("Branch: 3a noise frequency");
            T.Add(MoveTemp(O));
        }
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.Branch.SizeJitter");
            O.DisplayName = LOCTEXT("KnBranchSizeJitter", "Branch: size jitter");
            O.Category = ECategory::Growth;
            O.Widget = EWidgetKind::FloatSlider;
            O.MinValue = 0.0f;  O.MaxValue = 1.0f;
            O.Description = LOCTEXT("KnBranchSizeJitterDesc",
                "Up = more variance in branch splat sizes; 0 = uniform. Multiplies sigma by (1 + Jitter·noise) with noise ∈ [-1,1]. Position-keyed (deterministic per-splat) and applies live to already-active splats.");
            O.bHeadline = true;
            O.SortKey = TEXT("Branch: 3b size jitter");
            T.Add(MoveTemp(O));
        }
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.Branch.TiltJitter");
            O.DisplayName = LOCTEXT("KnBranchTiltJitter", "Branch: tilt jitter");
            O.Category = ECategory::Growth;
            O.Widget = EWidgetKind::FloatSlider;
            O.MinValue = 0.0f;  O.MaxValue = 1.0f;
            O.Description = LOCTEXT("KnBranchTiltJitterDesc",
                "Up = branch splats wobble harder off their tangent; 0 = locked to tangent. Max tilt = Jitter·45° around an axis perpendicular to the splat's major axis. Applies live.");
            O.bHeadline = true;
            O.SortKey = TEXT("Branch: 3c tilt jitter");
            T.Add(MoveTemp(O));
        }
        // SplatGrowth/FadeConform act 5 — Branch Coverage appearance pass.
        // Mode is the master; stem palette + transition distance shape modes 2/3.
        // Cluster: "Branch:" — covers both color knobs (this Combo + stem palette +
        // transition distance) and the shape knobs (Branch.BaseSize, Branch.Anisotropy).
        T.Add(Combo(
            TEXT("r.SplatRHI.BranchColorMode"),
            ECategory::Growth,
            LOCTEXT("KnBranchColorMode", "Branch: color mode"),
            {
                LOCTEXT("KnBranchColorModeMagenta",  "0 Magenta (debug)"),
                LOCTEXT("KnBranchColorModeInherit",  "1 Inherit (nearest PLY DC)"),
                LOCTEXT("KnBranchColorModeStem",     "2 Stem palette"),
                LOCTEXT("KnBranchColorModeLerp",     "3 Lerp (inherit → stem by Vol)"),
            }));
        // Mark the combo above as headline. Combo() doesn't take bHeadline; patch the
        // most-recently-added entry in place to keep the helper signature unchanged.
        // SortKey groups the Branch: cluster into three sub-blocks: 1=color, 2=shape,
        // 3=jitter. Without this, alphabetical sort scatters them (stem palette R/G/B
        // ends up between size jitter and tilt jitter, splitting the color family).
        T.Last().bHeadline = true;
        T.Last().SortKey = TEXT("Branch: 1a color mode");
        // Stem palette R/G/B are currently three float sliders carrying raw Kerbl f_dc
        // values; a future color-picker widget will subsume them. Until then, tooltip
        // tells the artist the decode rule so they aren't tweaking three opaque numbers.
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.StemColor.R");
            O.DisplayName = LOCTEXT("KnStemR", "Branch: stem palette R");
            O.SortKey = TEXT("Branch: 1b stem palette 1");
            O.Category = ECategory::Growth;
            O.Widget = EWidgetKind::FloatSlider;
            O.MinValue = -3.0f;  O.MaxValue = 3.0f;
            O.Description = LOCTEXT("KnStemRDesc",
                "Up = more red in the stem palette. Decoded sRGB = 0.5 + 0.282095·value, clamped [0,1]. "
                "For sRGB target R, type (R - 0.5) / 0.282095. Pending a proper color-picker widget.");
            O.bHeadline = true;
            O.IsEnabled = WhenInt(TEXT("r.SplatRHI.BranchColorMode"), {2, 3});
            T.Add(MoveTemp(O));
        }
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.StemColor.G");
            O.DisplayName = LOCTEXT("KnStemG", "Branch: stem palette G");
            O.SortKey = TEXT("Branch: 1b stem palette 2");
            O.Category = ECategory::Growth;
            O.Widget = EWidgetKind::FloatSlider;
            O.MinValue = -3.0f;  O.MaxValue = 3.0f;
            O.Description = LOCTEXT("KnStemGDesc",
                "Up = more green in the stem palette. Decoded sRGB = 0.5 + 0.282095·value, clamped [0,1]. "
                "For sRGB target G, type (G - 0.5) / 0.282095.");
            O.bHeadline = true;
            O.IsEnabled = WhenInt(TEXT("r.SplatRHI.BranchColorMode"), {2, 3});
            T.Add(MoveTemp(O));
        }
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.StemColor.B");
            O.DisplayName = LOCTEXT("KnStemB", "Branch: stem palette B");
            O.SortKey = TEXT("Branch: 1b stem palette 3");
            O.Category = ECategory::Growth;
            O.Widget = EWidgetKind::FloatSlider;
            O.MinValue = -3.0f;  O.MaxValue = 3.0f;
            O.Description = LOCTEXT("KnStemBDesc",
                "Up = more blue in the stem palette. Decoded sRGB = 0.5 + 0.282095·value, clamped [0,1]. "
                "For sRGB target B, type (B - 0.5) / 0.282095.");
            O.bHeadline = true;
            O.IsEnabled = WhenInt(TEXT("r.SplatRHI.BranchColorMode"), {2, 3});
            T.Add(MoveTemp(O));
        }
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.BranchColorTransitionDist");
            O.DisplayName = LOCTEXT("KnBranchColorTrans", "Branch: color transition distance (world cm)");
            O.SortKey = TEXT("Branch: 1c color transition distance");
            O.Category = ECategory::Growth;
            O.Widget = EWidgetKind::FloatSlider;
            O.MinValue = 0.1f;  O.MaxValue = 50.0f;
            O.Description = LOCTEXT("KnBranchColorTransDesc",
                "Up = wider transition zone (slower fade from inherited near the berry to stem palette far away); down = sharper transition. Branch color mode 3 (lerp) only.");
            O.bHeadline = true;
            O.IsEnabled = WhenInt(TEXT("r.SplatRHI.BranchColorMode"), {3});
            T.Add(MoveTemp(O));
        }
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.ReserveActivationRate");
            O.DisplayName = LOCTEXT("KnActivationRate", "Reserve activation rate (splats/sec)");
            O.Category = ECategory::Growth;
            O.Widget = EWidgetKind::FloatSlider;
            O.MinValue = 0.0f;  O.MaxValue = 10000.0f;
            O.Description = LOCTEXT("KnActivationRateDesc",
                "Drains the activation FIFO at a steady, framerate-independent rate. "
                "0 (or below) = drain-all burst.");
            O.bHeadline = true;
            T.Add(MoveTemp(O));
        }

        // ----- Affectors (SplatGrowth/Affectors Step (b) Sphere N) -----
        // One-word family (CONTEXT.md): bare "Affector ..." noun-modifier labels.
        // Lives in Growth alongside the act-4 stack it extends. Enable is the
        // switch; Radius is hard-inert when Enable is 0 (pre-staging the radius
        // while disabled has no observable effect — no actors are pushed yet).
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.Affector_Enable");
            O.DisplayName = LOCTEXT("SwAffectorEnable", "Affector enable");
            O.Category = ECategory::Growth;
            O.Widget = EWidgetKind::Checkbox;
            O.bHeadline = true;
            O.bIsSwitch = true;
            O.SwitchEngagedText = LOCTEXT("SwAffectorEnableEng",
                "Smin each AffectorActors entry's location into the act-4 union as a sphere (up to 8). Needs at least one actor in AffectorActors on the component.");
            T.Add(MoveTemp(O));
        }
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.Affector_Radius");
            O.DisplayName = LOCTEXT("KnAffectorRadius", "Affector radius (× PLY size)");
            O.Category = ECategory::Growth;
            O.Widget = EWidgetKind::FloatSlider;
            O.MinValue = 0.0f;  O.MaxValue = 1.0f;
            O.Description = LOCTEXT("KnAffectorRadiusDesc",
                "Up = bigger bulge as the affector passes through the union; down = a smaller dimple. "
                "Fraction of the asset bounding radius. Typical 0.05–0.2.");
            O.bHeadline = true;
            O.IsEnabled = WhenInt(TEXT("r.SplatRHI.Affector_Enable"), {1});
            T.Add(MoveTemp(O));
        }
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.Affector_DebugMesh");
            O.DisplayName = LOCTEXT("KnAffectorDebug", "Wireframe overlay (orange)");
            O.Category = ECategory::Growth;
            O.Widget = EWidgetKind::Checkbox;
            O.Description = LOCTEXT("KnAffectorDebugDesc",
                "Draws an orange wireframe sphere at the affector's current position, sized to "
                "Affector_Radius. Useful when the bulge is faint or the affector hasn't reached the skin yet.");
            T.Add(MoveTemp(O));
        }

        // ----- Sphere-union (non-headline) -----
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.SphereUnion_GridDiv");
            O.DisplayName = LOCTEXT("SuGridDiv", "Marching-cubes resolution");
            O.Category = ECategory::SphereUnion;
            O.Widget = EWidgetKind::IntSlider;
            O.MinValue = 4.0f;  O.MaxValue = 64.0f;
            T.Add(MoveTemp(O));
        }
        T.Add(Combo(
            TEXT("r.SplatRHI.SphereUnion_RadiusMode"),
            ECategory::SphereUnion,
            LOCTEXT("SuRadiusMode", "Radius mode"),
            {
                LOCTEXT("SuRMUniform", "Uniform radius"),
                LOCTEXT("SuRMPerSplat", "Per-splat from covariance"),
            }));
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.SphereUnion_RadiusScale");
            O.DisplayName = LOCTEXT("SuRadiusScale", "Radius scale (per-splat)");
            O.Category = ECategory::SphereUnion;
            O.Widget = EWidgetKind::FloatSlider;
            O.MinValue = 0.0f;  O.MaxValue = 5.0f;
            O.Description = LOCTEXT("SuRadiusScaleDesc",
                "Up = bigger per-splat spheres; down = smaller. Multiplier on max(σx,σy,σz). σ is std-dev and rendered splats span 2-3σ, so >1 typically knits the union together. Radius mode 1 only.");
            O.bHeadline = true;
            O.IsEnabled = WhenInt(TEXT("r.SplatRHI.SphereUnion_RadiusMode"), {1});
            T.Add(MoveTemp(O));
        }
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.SphereUnion_RadiusMax");
            O.DisplayName = LOCTEXT("SuRadiusMax", "Radius max (per-splat, × PLY size)");
            O.Category = ECategory::SphereUnion;
            O.Widget = EWidgetKind::FloatSlider;
            O.MinValue = 0.0f;  O.MaxValue = 0.5f;
            O.Description = LOCTEXT("SuRadiusMaxDesc",
                "Up = lets σ-outlier spheres get bigger; down = clamps them tighter. Absolute upper bound on per-splat radius, as a fraction of the bounding radius. Stops a few wide-σ Gaussians in the captured PLY from inflating MaxRadius → BVH skip-pad → pruning collapse. Radius mode 1 only.");
            O.bHeadline = true;
            O.IsEnabled = WhenInt(TEXT("r.SplatRHI.SphereUnion_RadiusMode"), {1});
            T.Add(MoveTemp(O));
        }
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.SphereUnion_VolumeRes");
            O.DisplayName = LOCTEXT("SuVolumeRes", "SDF volume resolution");
            O.Category = ECategory::SphereUnion;
            O.Widget = EWidgetKind::IntSlider;
            O.MinValue = 32.0f;  O.MaxValue = 256.0f;
            T.Add(MoveTemp(O));
        }
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.SphereUnion_Decimate");
            O.DisplayName = LOCTEXT("SuDecimate", "Decimate splats before bake");
            O.Category = ECategory::SphereUnion;
            O.Widget = EWidgetKind::Checkbox;
            T.Add(MoveTemp(O));
        }
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.SphereUnion_DecimateRes");
            O.DisplayName = LOCTEXT("SuDecimateRes", "Decimation grid resolution");
            O.Category = ECategory::SphereUnion;
            O.Widget = EWidgetKind::IntSlider;
            O.MinValue = 8.0f;  O.MaxValue = 256.0f;
            T.Add(MoveTemp(O));
        }
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.SphereUnionDebugMesh");
            O.DisplayName = LOCTEXT("SuDebugMesh", "Wireframe overlay (cyan)");
            O.Category = ECategory::SphereUnion;
            O.Widget = EWidgetKind::Checkbox;
            T.Add(MoveTemp(O));
        }

        // ----- Convex hull (smoke-test path) -----
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.ConvexHullTest");
            O.DisplayName = LOCTEXT("ChTest", "Use convex-hull SDF");
            O.Category = ECategory::ConvexHull;
            O.Widget = EWidgetKind::Checkbox;
            O.Description = LOCTEXT("ChTestDesc",
                "Skeleton (0) vs convex-hull (1) Newton-projection SDF. Concavity-free smoke test.");
            T.Add(MoveTemp(O));
        }
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.ConvexHullDebugMesh");
            O.DisplayName = LOCTEXT("ChDebugMesh", "Wireframe overlay (magenta)");
            O.Category = ECategory::ConvexHull;
            O.Widget = EWidgetKind::Checkbox;
            T.Add(MoveTemp(O));
        }

        // ----- SH color toolkit -----
        T.Add(Combo(
            TEXT("r.SplatRHI.SHMaxDegree"),
            ECategory::SH,
            LOCTEXT("ShMaxDeg", "SH max degree"),
            {
                LOCTEXT("Sh0", "0 — DC only"),
                LOCTEXT("Sh1", "1"),
                LOCTEXT("Sh2", "2"),
                LOCTEXT("Sh3", "3 — full Kerbl"),
            }));
        T.Add(Combo(
            TEXT("r.SplatRHI.SHDebug"),
            ECategory::SH,
            LOCTEXT("ShDebug", "SH debug viz"),
            {
                LOCTEXT("ShDbg0", "Normal Kerbl"),
                LOCTEXT("ShDbg1", "No clamp"),
                LOCTEXT("ShDbg2", "Signed viz"),
            }));
        T.Add(Combo(
            TEXT("r.SplatRHI.SHPermutation"),
            ECategory::SH,
            LOCTEXT("ShPerm", "f_rest permutation"),
            {
                LOCTEXT("ShP0", "Canonical"),
                LOCTEXT("ShP1", "Interleaved"),
                LOCTEXT("ShP2", "Shuffle"),
                LOCTEXT("ShP3", "Swap"),
                LOCTEXT("ShP4", "Reverse"),
                LOCTEXT("ShP5", "Shift"),
            }));
        T.Add(Combo(
            TEXT("r.SplatRHI.SHColorXform"),
            ECategory::SH,
            LOCTEXT("ShColorXform", "Color transform"),
            {
                LOCTEXT("ShCx0", "None"),
                LOCTEXT("ShCx1", "Iridescent"),
                LOCTEXT("ShCx2", "Chromatic aberration"),
                LOCTEXT("ShCx3", "Solarize"),
                LOCTEXT("ShCx4", "Wave"),
                LOCTEXT("ShCx5", "Negative flip"),
                LOCTEXT("ShCx6", "Gamma 2"),
                LOCTEXT("ShCx7", "sRGB"),
            }));
        T.Add(Combo(
            TEXT("r.SplatRHI.SHVolumeXform"),
            ECategory::SH,
            LOCTEXT("ShVolXform", "Volume color animation"),
            {
                LOCTEXT("ShVx0", "None"),
                LOCTEXT("ShVx1", "Pulse"),
                LOCTEXT("ShVx2", "Lava lamp"),
                LOCTEXT("ShVx3", "Anisotropic"),
                LOCTEXT("ShVx4", "Fresnel"),
            }));
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.SHColorXformStrength");
            O.DisplayName = LOCTEXT("ShXformStrength", "Color transform strength");
            O.Category = ECategory::SH;
            O.Widget = EWidgetKind::FloatSlider;
            O.MinValue = 0.0f;  O.MaxValue = 3.0f;
            T.Add(MoveTemp(O));
        }
        T.Add(Combo(
            TEXT("r.SplatRHI.SHBandMod"),
            ECategory::SH,
            LOCTEXT("ShBandMod", "Per-band amplitude modulation"),
            {
                LOCTEXT("ShBm0", "None"),
                LOCTEXT("ShBm1", "Pulse"),
                LOCTEXT("ShBm2", "Breathe"),
                LOCTEXT("ShBm3", "Sequential"),
                LOCTEXT("ShBm4", "Sweep"),
                LOCTEXT("ShBm5", "Ripple"),
                LOCTEXT("ShBm6", "Continuous sweep"),
            }));

        // ----- Render pipeline -----
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.TonemapSpike");
            O.DisplayName = LOCTEXT("RpTonemapSpike", "Tonemap-spike plumbing");
            O.Category = ECategory::RenderPipeline;
            O.Widget = EWidgetKind::Checkbox;
            O.Description = LOCTEXT("RpTonemapSpikeDesc",
                "Master enable for the post-tonemap composite hook that Spike-mode output writes into. "
                "Render mode: Tile composite sets this on; usually toggle Render mode, not this directly.");
            T.Add(MoveTemp(O));
        }
        T.Add(Combo(
            TEXT("r.SplatRHI.SpikeMode"),
            ECategory::RenderPipeline,
            LOCTEXT("RpSpikeMode", "Spike-mode output"),
            {
                LOCTEXT("RpSm0", "0 Test pattern"),
                LOCTEXT("RpSm1", "1 Tile-occupancy heatmap"),
                LOCTEXT("RpSm2", "2 Real per-tile raster"),
            }));
        T.Last().Description = LOCTEXT("RpSpikeModeDesc",
            "What the composite hook writes: a centered test disc, a heatmap of per-tile splat "
            "counts (good for spotting dense tiles), or the real Gaussian raster. Render mode: "
            "Tile composite sets this to Real per-tile raster.");
        T.Add(Combo(
            TEXT("r.SplatRHI.RenderMode"),
            ECategory::RenderPipeline,
            LOCTEXT("RpRenderMode", "Render mode"),
            {
                LOCTEXT("RpRm0", "0 Legacy VF-draw"),
                LOCTEXT("RpRm1", "1 Tile composite"),
            }));
        T.Last().Description = LOCTEXT("RpRenderModeDesc",
            "The big switch. Legacy VF-draw = vertex-factory scene-color pass. Tile composite = "
            "the tile-binned post-tonemap path (sets Tonemap-spike, Spike-mode → raster, "
            "Suppress original draw, and Sort strategy → Global Radix in one shot).");
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.SuppressOriginalDraw");
            O.DisplayName = LOCTEXT("RpSuppress", "Suppress original draw");
            O.Category = ECategory::RenderPipeline;
            O.Widget = EWidgetKind::Checkbox;
            O.Description = LOCTEXT("RpSuppressDesc",
                "Hides the legacy vertex-factory draw so only the tile composite shows. The work "
                "still runs — this only suppresses the draw. Render mode: Tile composite sets it on.");
            T.Add(MoveTemp(O));
        }
        T.Add(Combo(
            TEXT("r.SplatRHI.SceneDepthGate"),
            ECategory::RenderPipeline,
            LOCTEXT("RpDepthGate", "Scene-depth occlusion"),
            {
                LOCTEXT("RpDg0", "0 Off"),
                LOCTEXT("RpDg1", "1 Soft CDF-erf"),
                LOCTEXT("RpDg2", "2 Visualize"),
                LOCTEXT("RpDg3", "3 Hard cutoff"),
            }));
        T.Last().Description = LOCTEXT("RpDepthGateDesc",
            "How tile-composited splats are occluded by scene depth. Soft = error-function blend "
            "across the depth boundary (splats fade behind geometry); Visualize = debug the gate "
            "weight; Hard = binary cutoff. Off ignores scene depth (splats draw over everything).");
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.MaxTilesPerSplatBudget");
            O.DisplayName = LOCTEXT("RpTileBudget", "Max tiles per splat");
            O.Category = ECategory::RenderPipeline;
            O.Widget = EWidgetKind::IntSlider;
            O.MinValue = 1.0f;  O.MaxValue = 256.0f;
            O.Description = LOCTEXT("RpTileBudgetDesc",
                "Per-splat tile-AABB cap (the square Aspect clamp reshapes). Bigger = fewer "
                "clamped-square artifacts on close-up splats, but more memory: ≈ NumSplats × "
                "Budget × 8 B for the entry buffer, plus ~16 B more under Global Radix (the radix "
                "pair buffers) → ~3× total. 1.5M splats, Global Radix: 128 ≈ 4.6 GB, 256 ≈ 9.2 GB. "
                "Turn on Readback alloc (Sort) to size to actual usage instead of worst case.");
            T.Add(MoveTemp(O));
        }
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.AspectClamp");
            O.DisplayName = LOCTEXT("RpAspectClamp", "Aspect clamp (square → rectangle)");
            O.Category = ECategory::RenderPipeline;
            O.Widget = EWidgetKind::Checkbox;
            O.Description = LOCTEXT("RpAspectClampDesc",
                "Off = an over-budget splat's tile footprint is clamped to a square (legacy), which "
                "cuts close-up splats into visible squares on the model interior. On = clamp to a "
                "rectangle that splits the same tile budget by the splat's aspect, so thin/long "
                "splats reach along their long axis. Same memory either way. A/B experiment, default off.");
            T.Add(MoveTemp(O));
        }
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.TileSize");
            O.DisplayName = LOCTEXT("RpTileSize", "Tile size (px)");
            O.Category = ECategory::RenderPipeline;
            O.Widget = EWidgetKind::IntSlider;
            O.MinValue = 16.0f;  O.MaxValue = 64.0f;
            O.Description = LOCTEXT("RpTileSizeDesc",
                "Pixel edge of one raster tile / workgroup. Snapped to a multiple of 16 (16/32/48/64); "
                "16 is the baseline. Bigger tiles share each tile's sorted splat list across more "
                "pixels, which smooths close-range tile-boundary artifacts, and cut the tile count "
                "(needed above ~1080p — at 16, 1440p exceeds the 8192-tile prefix-scan limit). Cost: "
                "longer per-pixel splat lists under Global Radix, so the raster pass can get slower "
                "even as artifacts improve. A/B under Global Radix; 32 is the sweet spot so far.");
            T.Add(MoveTemp(O));
        }

        // ----- Sort -----
        T.Add(Combo(
            TEXT("r.SplatRHI.SortStrategy"),
            ECategory::Sort,
            LOCTEXT("SoStrategy", "Sort strategy"),
            {
                LOCTEXT("SoSt0", "0 Bitonic Cap"),
                LOCTEXT("SoSt1", "1 Depth Drop"),
                LOCTEXT("SoSt2", "2 Global Radix"),
            }));
        // Nicknames per the project naming protocol (no bare ordinals).
        T.Last().Description = LOCTEXT("SoStrategyDesc",
            "Per-tile sort for the tile-composite raster. Bitonic Cap = per-tile 1024 cap + "
            "bitonic sort (drops past the cap → a visible grid in dense regions). Depth Drop = "
            "histogram + cutoff, drops the far-most splats bucket-aligned across tiles. "
            "Global Radix = no per-tile cap, default-correct (Render mode: Tile composite sets this).");
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.SortActualCount");
            O.DisplayName = LOCTEXT("SoActualCount", "Adaptive sort range");
            O.Category = ECategory::Sort;
            O.Widget = EWidgetKind::Checkbox;
            O.Description = LOCTEXT("SoActualCountDesc",
                "On = sort only as far as last frame's pair count needed (with a safety multiplier); off = sort the full MaxPairCount buffer every frame. On is faster; flip off if you see sort flicker on fast camera moves.");
            T.Add(MoveTemp(O));
        }
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.SortSafetyMultiplier");
            O.DisplayName = LOCTEXT("SoSafetyMult", "Sort safety multiplier");
            O.Category = ECategory::Sort;
            O.Widget = EWidgetKind::FloatSlider;
            O.MinValue = 1.0f;  O.MaxValue = 8.0f;
            O.Description = LOCTEXT("SoSafetyMultDesc",
                "Headroom applied to last frame's pair count for both Adaptive sort range and "
                "Readback alloc. Higher = more resilient to sudden spikes on fast camera moves "
                "(fewer dropped splats / less sort flicker), but less memory and sort time saved. "
                "Default 2.0.");
            T.Add(MoveTemp(O));
        }
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.ReadbackAlloc");
            O.DisplayName = LOCTEXT("SoReadbackAlloc", "Readback alloc (shrink buffers)");
            O.Category = ECategory::Sort;
            O.Widget = EWidgetKind::Checkbox;
            O.Description = LOCTEXT("SoReadbackAllocDesc",
                "Global Radix only. Off = size the tile/radix buffers for the worst case "
                "(NumSplats × Max tiles per splat). On = size them to last frame's actual pair "
                "count × Sort safety multiplier — frees most of the tile-composite memory so a "
                "high Max-tiles-per-splat stops tanking to OOM. Overflow drops splats, never "
                "crashes. A/B experiment, default off.");
            T.Add(MoveTemp(O));
        }
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.GaussianRasterSort");
            O.DisplayName = LOCTEXT("SoGaussianRaster", "Depth-sort splats (legacy raster)");
            O.Category = ECategory::Sort;
            O.Widget = EWidgetKind::Checkbox;
            O.Description = LOCTEXT("SoGaussianRasterDesc",
                "Legacy-raster diagnostic. Off = render in cull-output order (identity index, no depth sort); on = bitonic depth sort. Off only useful for diagnosing whether sort is the bottleneck or the source of an artifact.");
            T.Add(MoveTemp(O));
        }

        // ----- Diagnostics -----
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.PrintPairCount");
            O.DisplayName = LOCTEXT("DgPrintPair", "Log pair count (1/sec)");
            O.Category = ECategory::Diagnostics;
            O.Widget = EWidgetKind::Checkbox;
            T.Add(MoveTemp(O));
        }
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.LogNeighborGridDrops");
            O.DisplayName = LOCTEXT("DgLogDrops", "Log neighbor-grid overflow");
            O.Category = ECategory::Diagnostics;
            O.Widget = EWidgetKind::Checkbox;
            T.Add(MoveTemp(O));
        }
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.DebugSDFVolumeReadback");
            O.DisplayName = LOCTEXT("DgSDFReadback", "SDF volume readback (one-shot)");
            O.Category = ECategory::Diagnostics;
            O.Widget = EWidgetKind::Checkbox;
            O.Description = LOCTEXT("DgSDFReadbackDesc",
                "Toggle off → on to re-run the readback.");
            T.Add(MoveTemp(O));
        }
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.BVHDebugLevel");
            O.DisplayName = LOCTEXT("DgBVHLevel", "BVH AABB draw level (-1 = off)");
            O.Category = ECategory::Diagnostics;
            O.Widget = EWidgetKind::IntSlider;
            O.MinValue = -1.0f;  O.MaxValue = 12.0f;
            T.Add(MoveTemp(O));
        }

        // ----- Ray tracing -----
        {
            FOverride O;
            O.CVarName = TEXT("r.SplatRHI.RayTracing.RefitPerFrame");
            O.DisplayName = LOCTEXT("RtRefit", "Refit BLAS every frame");
            O.Category = ECategory::RayTracing;
            O.Widget = EWidgetKind::Checkbox;
            T.Add(MoveTemp(O));
        }

        return T;
    }

    // ----------------------------------------------------------------------

    static int32 CategoryDisplayOrder(ECategory C)
    {
        // Headline always sorts first via the bHeadline flag, regardless of
        // the entry's declared Category. Among non-headline entries this is
        // the order of the collapsible sections.
        switch (C)
        {
        case ECategory::Headline:       return 0;
        case ECategory::SphereUnion:    return 1;
        case ECategory::Growth:         return 2;
        case ECategory::ConvexHull:     return 3;
        case ECategory::SH:             return 4;
        case ECategory::RenderPipeline: return 5;
        case ECategory::Sort:           return 6;
        case ECategory::Diagnostics:    return 7;
        case ECategory::RayTracing:     return 8;
        case ECategory::Other:          return 9;
        }
        return 10;
    }

    FText GetCategoryDisplayName(ECategory C)
    {
        switch (C)
        {
        case ECategory::Headline:       return LOCTEXT("CatHeadline",       "Switches & Knobs");
        case ECategory::SphereUnion:    return LOCTEXT("CatSphereUnion",    "Sphere Union & SDF");
        case ECategory::Growth:         return LOCTEXT("CatGrowth",         "Growth — Projection, Conform, Coverage");
        case ECategory::ConvexHull:     return LOCTEXT("CatConvexHull",     "Convex Hull (smoke test)");
        case ECategory::SH:             return LOCTEXT("CatSH",             "SH Color Toolkit");
        case ECategory::RenderPipeline: return LOCTEXT("CatRenderPipe",     "Render Pipeline");
        case ECategory::Sort:           return LOCTEXT("CatSort",           "Sort");
        case ECategory::Diagnostics:    return LOCTEXT("CatDiagnostics",    "Diagnostics");
        case ECategory::RayTracing:     return LOCTEXT("CatRayTracing",     "Ray Tracing");
        case ECategory::Other:          return LOCTEXT("CatOther",          "Other");
        }
        return FText::GetEmpty();
    }

    FText GetCategoryTooltip(ECategory C)
    {
        switch (C)
        {
        case ECategory::SphereUnion:
            return LOCTEXT("CatSphereUnionTip",
                "Sphere-union baking and live-union surface. The headline switch toggles the bake; "
                "the headline knobs (Constant radius / Radius scale / Radius max / Bevel smoothness) shape "
                "the surface and are auto-rebaked.");
        case ECategory::Growth:
            return LOCTEXT("CatGrowthTip",
                "Acts 3–5: gated projection, conform pacing, and branch-coverage activation.");
        case ECategory::ConvexHull:
            return LOCTEXT("CatConvexHullTip",
                "Convex-hull SDF path. Concavity-free — not the union-growth target shape.");
        case ECategory::SH:
            return LOCTEXT("CatSHTip",
                "Per-band SH amplitude, color transforms, and volume animation. "
                "Out of scope for union growth.");
        case ECategory::RenderPipeline:
            return LOCTEXT("CatRenderPipeTip",
                "RenderMode and tile-composite plumbing.");
        case ECategory::Sort:
            return LOCTEXT("CatSortTip",
                "Sort strategy and headroom for the tile-composite pipeline.");
        case ECategory::Diagnostics:
            return LOCTEXT("CatDiagnosticsTip",
                "Logging, readback, and debug-mesh overlays.");
        case ECategory::RayTracing:
            return LOCTEXT("CatRayTracingTip",
                "BLAS refit cadence for the H8 RT instrumentation.");
        default:
            return FText::GetEmpty();
        }
    }

    // ----------------------------------------------------------------------

    TArray<FResolvedEntry> BuildRegistry()
    {
        const TArray<FOverride> Overrides = BuildOverrideTable();

        TMap<FString, const FOverride*> ByName;
        ByName.Reserve(Overrides.Num());
        for (const FOverride& O : Overrides)
        {
            ByName.Add(FString(O.CVarName), &O);
        }

        TArray<FResolvedEntry> Out;

        IConsoleManager::Get().ForEachConsoleObjectThatStartsWith(
            FConsoleObjectVisitor::CreateLambda(
                [&Out, &ByName](const TCHAR* Name, IConsoleObject* Obj)
                {
                    IConsoleVariable* CVar = Obj ? Obj->AsVariable() : nullptr;
                    if (!CVar)
                    {
                        // Not a CVar (IConsoleCommand / sink). Emit a button row only if the
                        // override table curates this name as a Button; everything else (engine
                        // sinks, uncurated commands) isn't panel content. CVarName carries the
                        // command string the panel runs on click.
                        if (const FOverride* const* Found = ByName.Find(FString(Name)))
                        {
                            const FOverride& O = **Found;
                            if (O.Widget == EWidgetKind::Button)
                            {
                                FResolvedEntry B;
                                B.CVarName    = Name;
                                B.DisplayName = O.DisplayName;
                                B.Description = O.Description;
                                B.Category    = O.Category;
                                B.Widget      = EWidgetKind::Button;
                                B.IsEnabled   = O.IsEnabled;
                                B.SortKey     = O.SortKey;
                                Out.Add(MoveTemp(B));
                            }
                        }
                        return;  // skip plain IConsoleCommands and registered sinks
                    }

                    FResolvedEntry E;
                    E.CVar = CVar;
                    E.CVarName = Name;
                    E.bIsFloat = CVar->IsVariableFloat();

                    if (const FOverride* const* Found = ByName.Find(E.CVarName))
                    {
                        const FOverride& O = **Found;
                        E.DisplayName       = O.DisplayName;
                        E.Description       = O.Description;
                        E.Category          = O.Category;
                        E.Widget            = O.Widget;
                        E.MinValue          = O.MinValue;
                        E.MaxValue          = O.MaxValue;
                        E.EnumLabels        = O.EnumLabels;
                        E.bHeadline         = O.bHeadline;
                        E.bIsSwitch         = O.bIsSwitch;
                        E.SwitchEngagedText = O.SwitchEngagedText;
                        E.IsEnabled         = O.IsEnabled;
                        E.SortKey           = O.SortKey;
                    }
                    else
                    {
                        // Strip the `r.SplatRHI.` prefix for a tidy label.
                        const FString Stripped = E.CVarName.RightChop(11);
                        E.DisplayName = FText::FromString(Stripped);
                        E.Category    = ECategory::Other;
                        E.Widget      = E.bIsFloat ? EWidgetKind::FloatSpinner
                                                   : EWidgetKind::IntSlider;
                        E.MinValue    = 0.0f;
                        E.MaxValue    = E.bIsFloat ? 1.0f : 10.0f;
                    }

                    if (E.Description.IsEmpty())
                    {
                        const TCHAR* Help = CVar->GetHelp();
                        if (Help && *Help)
                        {
                            E.Description = FText::FromString(Help);
                        }
                    }

                    // Snapshot the current value as the "reset" target. The
                    // panel is typically opened before tweaking, so this is
                    // effectively the engine default.
                    E.DefaultValueString = CVar->GetString();

                    Out.Add(MoveTemp(E));
                }),
            TEXT("r.SplatRHI."));

        // Stable sort: headlines first (switches before knobs), then by category,
        // then alphabetically by display name within a category.
        Out.Sort([](const FResolvedEntry& A, const FResolvedEntry& B)
        {
            if (A.bHeadline != B.bHeadline) return A.bHeadline;
            if (A.bHeadline && B.bHeadline)
            {
                if (A.bIsSwitch != B.bIsSwitch) return A.bIsSwitch;
            }
            const int32 OA = CategoryDisplayOrder(A.Category);
            const int32 OB = CategoryDisplayOrder(B.Category);
            if (OA != OB) return OA < OB;
            // SortKey overrides DisplayName when set — used to force natural order
            // on entries whose alphabetical-by-label is silly (e.g. RGB triplets).
            const FString KA = A.SortKey.IsEmpty() ? A.DisplayName.ToString() : A.SortKey;
            const FString KB = B.SortKey.IsEmpty() ? B.DisplayName.ToString() : B.SortKey;
            return KA.Compare(KB) < 0;
        });

        return Out;
    }
}

#undef LOCTEXT_NAMESPACE
