// Copyright Epic Games, Inc. All Rights Reserved.

#pragma once

#include "CoreMinimal.h"
#include "Internationalization/Text.h"
#include "Templates/Function.h"

class IConsoleVariable;

namespace SplatRHIEditor::Registry
{
    // How a CVar row should render. `Auto` falls back to a generic spinner picked
    // from the CVar's variable type — used for auto-discovered CVars without an
    // entry in the curated override table.
    enum class EWidgetKind : uint8
    {
        Auto,
        Checkbox,      // int CVar treated as bool (0/1)
        IntSlider,     // int CVar with explicit Min/Max
        IntCombo,      // int CVar with named EnumLabels (index = value)
        FloatSlider,   // float CVar with explicit Min/Max
        FloatSpinner,  // float CVar without bounded slider
        Button,        // IConsoleCommand trigger (no CVar); CVarName holds the command to run
    };

    // Section in the panel. Order in the enum matches the on-screen sort order.
    // `Headline` is the always-visible top section for the 4 switches + 7 knobs
    // the project's Fade-and-Conform knob card calls out.
    enum class ECategory : uint8
    {
        Headline,        // sentinel — selected by FOverride::bHeadline, not assigned directly
        SphereUnion,     // sphere-union bake + tuning (full, including the headline knobs)
        Growth,          // gated projection, conform speed, branch coverage, fade
        ConvexHull,      // hull smoke-test path
        SH,              // SH color toolkit (out of scope for union growth)
        RenderPipeline,  // tonemap spike, render mode, scene-depth gate, tile budget
        Sort,            // sort strategy + headroom
        Diagnostics,     // logging / readback / debug-mesh overlays
        RayTracing,      // RT BLAS refit
        Other,           // anything r.SplatRHI.* that the override table didn't claim
    };

    // Hand-curated override for a known CVar. Fields left at defaults fall
    // through to auto-discovered values (help string -> Description, etc.).
    struct FOverride
    {
        const TCHAR* CVarName = nullptr;        // exact, full CVar name (e.g. TEXT("r.SplatRHI.SDFUnion"))
        FText        DisplayName;                // short, panel-facing label
        FText        Description;                // hover tooltip; empty -> CVar help
        ECategory    Category = ECategory::Other;
        EWidgetKind  Widget = EWidgetKind::Auto;
        float        MinValue = 0.0f;            // for IntSlider/FloatSlider
        float        MaxValue = 1.0f;
        TArray<FText> EnumLabels;                // IntCombo: index = CVar value
        bool         bHeadline = false;          // place in top section
        bool         bIsSwitch = false;          // headline gate — engage/disengage styling
        FText        SwitchEngagedText;          // "Engaged: bake the berry volume" etc.
        // Mode-dependent row: returns true when this knob is meaningful (master CVar
        // in an activating state). Empty (unset) -> always enabled. Read by the
        // panel each frame; widget renders disabled and label subdued when false.
        // See CONTEXT.md "Mode-dependent rows".
        TFunction<bool()> IsEnabled;
        // Override the sort key within a category. Empty -> sort by DisplayName.
        // Use when the natural order (e.g. R, G, B) doesn't match alphabetical.
        FString SortKey;
    };

    // Final entry the panel renders. Built by merging the override table with
    // an `r.SplatRHI.*` walk of IConsoleManager.
    struct FResolvedEntry
    {
        IConsoleVariable* CVar = nullptr;
        FString       CVarName;
        FText         DisplayName;
        FText         Description;
        ECategory     Category = ECategory::Other;
        EWidgetKind   Widget = EWidgetKind::Auto;
        float         MinValue = 0.0f;
        float         MaxValue = 1.0f;
        TArray<FText> EnumLabels;
        bool          bHeadline = false;
        bool          bIsSwitch = false;
        FText         SwitchEngagedText;
        TFunction<bool()> IsEnabled;             // empty -> always enabled
        FString       SortKey;                   // empty -> sort by DisplayName

        bool          bIsFloat = false;          // resolved from CVar->IsVariableFloat()
        FString       DefaultValueString;        // snapshot at registry-build for the reset arrow
    };

    // Walk IConsoleManager for everything beginning with `r.SplatRHI.`, merge
    // with the override table, snapshot defaults, and return in display order.
    TArray<FResolvedEntry> BuildRegistry();

    FText  GetCategoryDisplayName(ECategory Category);
    FText  GetCategoryTooltip(ECategory Category);
}
