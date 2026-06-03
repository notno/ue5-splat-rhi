// Copyright Epic Games, Inc. All Rights Reserved.

#pragma once

#include "CoreMinimal.h"
#include "Widgets/SCompoundWidget.h"
#include "Widgets/DeclarativeSyntaxSupport.h"
#include "Widgets/SplatRHICVarRegistry.h"

class SVerticalBox;

// Slate panel that exposes every `r.SplatRHI.*` CVar as a labelled control,
// laid out into a "Switches & Knobs" headline section followed by collapsible
// per-subsystem categories. Two-way bound: widgets read the CVar each paint,
// and write back via IConsoleVariable::Set with ECVF_SetByConsole.
class SSplatRHIControlsPanel : public SCompoundWidget
{
public:
    SLATE_BEGIN_ARGS(SSplatRHIControlsPanel) {}
    SLATE_END_ARGS()

    void Construct(const FArguments& InArgs);

private:
    // The registry snapshot, kept alive for the panel's lifetime so the
    // TArray<FText> enum-label storage backing the SComboBox items outlives
    // the widgets that point at it.
    TArray<SplatRHIEditor::Registry::FResolvedEntry> Entries;

    // Per-combo-row backing storage. Each row carries a TArray<TSharedPtr<FText>>
    // built once during Construct; the SComboBox's ItemSource is a raw pointer
    // into this map, so the entries must not move after construction.
    TMap<FString, TArray<TSharedPtr<FText>>> ComboItemsByCVar;

    // Helpers.
    TSharedRef<SWidget> BuildHeadlineSection();
    TSharedRef<SWidget> BuildCategorySection(SplatRHIEditor::Registry::ECategory Category);
    TSharedRef<SWidget> BuildRow(const SplatRHIEditor::Registry::FResolvedEntry& Entry);
    TSharedRef<SWidget> BuildEditorWidget(const SplatRHIEditor::Registry::FResolvedEntry& Entry);

    // Reset arrow per row.
    void ResetCVarToDefault(FString CVarName);
};
