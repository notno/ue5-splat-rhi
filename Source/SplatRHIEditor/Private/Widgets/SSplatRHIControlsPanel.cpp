// Copyright Epic Games, Inc. All Rights Reserved.

#include "Widgets/SSplatRHIControlsPanel.h"

#include "HAL/IConsoleManager.h"
#include "Styling/AppStyle.h"
#include "Widgets/Layout/SBorder.h"
#include "Widgets/Layout/SBox.h"
#include "Widgets/Layout/SExpandableArea.h"
#include "Widgets/Layout/SScrollBox.h"
#include "Widgets/Layout/SUniformGridPanel.h"
#include "Widgets/SBoxPanel.h"
#include "Widgets/Images/SImage.h"
#include "Widgets/Input/SButton.h"
#include "Widgets/Input/SCheckBox.h"
#include "Widgets/Input/SComboBox.h"
#include "Widgets/Input/SSpinBox.h"
#include "Widgets/Text/STextBlock.h"

#define LOCTEXT_NAMESPACE "SplatRHIEditor"

namespace
{
    using namespace SplatRHIEditor::Registry;

    // CVar writes go through the string form so this works across UE 5.x
    // without depending on overload availability.
    void SetCVarFloat(IConsoleVariable* CVar, float Value)
    {
        if (CVar) { CVar->Set(*FString::SanitizeFloat(Value), ECVF_SetByConsole); }
    }
    void SetCVarInt(IConsoleVariable* CVar, int32 Value)
    {
        if (CVar) { CVar->Set(*FString::FromInt(Value), ECVF_SetByConsole); }
    }

    constexpr float LabelColumnWidth = 260.0f;
    constexpr float ResetButtonWidth = 22.0f;
}

void SSplatRHIControlsPanel::Construct(const FArguments& InArgs)
{
    Entries = BuildRegistry();

    // Pre-build the combo-box backing arrays for any IntCombo entry. The
    // SComboBox's ItemSource is a raw pointer into this map's TArray, so it
    // must not be reallocated after the widget is built — populate now,
    // never mutate later.
    for (const FResolvedEntry& E : Entries)
    {
        if (E.Widget == EWidgetKind::IntCombo && E.EnumLabels.Num() > 0)
        {
            TArray<TSharedPtr<FText>>& Items = ComboItemsByCVar.Add(E.CVarName);
            Items.Reserve(E.EnumLabels.Num());
            for (const FText& Label : E.EnumLabels)
            {
                Items.Add(MakeShared<FText>(Label));
            }
        }
    }

    // Build the body: headline section, then one collapsible area per non-empty
    // category that has at least one non-headline entry.
    TSharedRef<SVerticalBox> Body = SNew(SVerticalBox);

    Body->AddSlot()
        .AutoHeight()
        .Padding(8.0f, 8.0f, 8.0f, 4.0f)
        [
            BuildHeadlineSection()
        ];

    static const ECategory CategoryOrder[] =
    {
        ECategory::SphereUnion,
        ECategory::Growth,
        ECategory::ConvexHull,
        ECategory::SH,
        ECategory::RenderPipeline,
        ECategory::Sort,
        ECategory::Diagnostics,
        ECategory::RayTracing,
        ECategory::Other,
    };

    for (ECategory Cat : CategoryOrder)
    {
        // Skip if every entry in this category is in the headline already.
        bool bHasNonHeadline = false;
        for (const FResolvedEntry& E : Entries)
        {
            if (E.Category == Cat && !E.bHeadline) { bHasNonHeadline = true; break; }
        }
        if (!bHasNonHeadline) { continue; }

        Body->AddSlot()
            .AutoHeight()
            .Padding(8.0f, 2.0f)
            [
                BuildCategorySection(Cat)
            ];
    }

    ChildSlot
    [
        SNew(SScrollBox)
        + SScrollBox::Slot()
        [
            Body
        ]
    ];
}

TSharedRef<SWidget> SSplatRHIControlsPanel::BuildHeadlineSection()
{
    TSharedRef<SVerticalBox> Switches = SNew(SVerticalBox);
    TSharedRef<SVerticalBox> Knobs    = SNew(SVerticalBox);

    int32 NumSwitches = 0, NumKnobs = 0;
    for (const FResolvedEntry& E : Entries)
    {
        if (!E.bHeadline) { continue; }
        if (E.bIsSwitch)
        {
            Switches->AddSlot().AutoHeight().Padding(0.0f, 2.0f) [ BuildRow(E) ];
            ++NumSwitches;
        }
        else
        {
            Knobs->AddSlot().AutoHeight().Padding(0.0f, 2.0f) [ BuildRow(E) ];
            ++NumKnobs;
        }
    }

    const FText IntroText = LOCTEXT("HeadlineIntro",
        "Switches engage paths (set once). Knobs are the continuous tuning surface — "
        "see the wiki's Fade-and-Conform knob card for the canonical guidance.");

    return SNew(SBorder)
        .BorderImage(FAppStyle::Get().GetBrush("ToolPanel.GroupBorder"))
        .Padding(8.0f)
        [
            SNew(SVerticalBox)

            + SVerticalBox::Slot()
            .AutoHeight()
            .Padding(0.0f, 0.0f, 0.0f, 4.0f)
            [
                SNew(STextBlock)
                .Text(LOCTEXT("HeadlineTitle", "Switches & Knobs"))
                .Font(FAppStyle::Get().GetFontStyle("HeadingExtraSmall"))
            ]

            + SVerticalBox::Slot()
            .AutoHeight()
            .Padding(0.0f, 0.0f, 0.0f, 6.0f)
            [
                SNew(STextBlock)
                .Text(IntroText)
                .AutoWrapText(true)
                .ColorAndOpacity(FSlateColor::UseSubduedForeground())
            ]

            + SVerticalBox::Slot()
            .AutoHeight()
            [
                SNew(SUniformGridPanel)
                .SlotPadding(FMargin(6.0f, 4.0f))

                + SUniformGridPanel::Slot(0, 0)
                [
                    SNew(SVerticalBox)
                    + SVerticalBox::Slot().AutoHeight().Padding(0.0f, 0.0f, 0.0f, 4.0f)
                    [
                        SNew(STextBlock)
                        .Text(FText::Format(
                            LOCTEXT("SwitchesHeader", "Switches ({0})"),
                            FText::AsNumber(NumSwitches)))
                        .Font(FAppStyle::Get().GetFontStyle("BoldFont"))
                    ]
                    + SVerticalBox::Slot().AutoHeight() [ Switches ]
                ]

                + SUniformGridPanel::Slot(1, 0)
                [
                    SNew(SVerticalBox)
                    + SVerticalBox::Slot().AutoHeight().Padding(0.0f, 0.0f, 0.0f, 4.0f)
                    [
                        SNew(STextBlock)
                        .Text(FText::Format(
                            LOCTEXT("KnobsHeader", "Knobs ({0})"),
                            FText::AsNumber(NumKnobs)))
                        .Font(FAppStyle::Get().GetFontStyle("BoldFont"))
                    ]
                    + SVerticalBox::Slot().AutoHeight() [ Knobs ]
                ]
            ]
        ];
}

TSharedRef<SWidget> SSplatRHIControlsPanel::BuildCategorySection(ECategory Category)
{
    TSharedRef<SVerticalBox> Inner = SNew(SVerticalBox);

    int32 Count = 0;
    for (const FResolvedEntry& E : Entries)
    {
        if (E.Category != Category || E.bHeadline) { continue; }
        Inner->AddSlot().AutoHeight().Padding(0.0f, 2.0f) [ BuildRow(E) ];
        ++Count;
    }

    const FText Title = FText::Format(
        LOCTEXT("CategoryTitleFmt", "{0}  ({1})"),
        GetCategoryDisplayName(Category),
        FText::AsNumber(Count));

    const FText Tip = GetCategoryTooltip(Category);

    const bool bInitiallyCollapsed =
        (Category != ECategory::SphereUnion && Category != ECategory::Growth);

    return SNew(SExpandableArea)
        .InitiallyCollapsed(bInitiallyCollapsed)
        .AreaTitle(Title)
        .ToolTipText(Tip.IsEmpty() ? Title : Tip)
        .BorderImage(FAppStyle::Get().GetBrush("ToolPanel.GroupBorder"))
        .BodyContent()
        [
            SNew(SBox).Padding(8.0f)
            [
                Inner
            ]
        ];
}

TSharedRef<SWidget> SSplatRHIControlsPanel::BuildRow(const FResolvedEntry& Entry)
{
    const FString CVarNameCopy = Entry.CVarName;

    // Tooltip: prefer the curated Description; if empty (Other-category rows),
    // it will already have been filled with the CVar's GetHelp() during registry
    // build. We also append the raw CVar name so power users can spot it.
    const FText TooltipText = Entry.Description.IsEmpty()
        ? FText::FromString(Entry.CVarName)
        : FText::Format(
            LOCTEXT("RowTooltipFmt", "{0}\n\n{1}"),
            Entry.Description,
            FText::FromString(Entry.CVarName));

    // Mode-dependent rows (CONTEXT.md "Mode-dependent rows"). Polled each frame
    // via TAttribute. Empty predicate -> always enabled.
    const TFunction<bool()> Pred = Entry.IsEnabled;
    TAttribute<bool> EnabledAttr = Pred
        ? TAttribute<bool>::Create(TAttribute<bool>::FGetter::CreateLambda(
            [Pred]() { return Pred(); }))
        : TAttribute<bool>(true);
    TAttribute<FSlateColor> LabelColorAttr = Pred
        ? TAttribute<FSlateColor>::Create(TAttribute<FSlateColor>::FGetter::CreateLambda(
            [Pred]()
            {
                return Pred() ? FSlateColor::UseForeground()
                              : FSlateColor::UseSubduedForeground();
            }))
        : TAttribute<FSlateColor>(FSlateColor::UseForeground());

    TSharedRef<SHorizontalBox> Row = SNew(SHorizontalBox);

    // Label.
    Row->AddSlot()
        .AutoWidth()
        .VAlign(VAlign_Center)
        .Padding(0.0f, 0.0f, 8.0f, 0.0f)
        [
            SNew(SBox)
            .WidthOverride(LabelColumnWidth)
            [
                SNew(STextBlock)
                .Text(Entry.DisplayName)
                .ToolTipText(TooltipText)
                .AutoWrapText(true)
                .ColorAndOpacity(LabelColorAttr)
            ]
        ];

    // Editor widget (fills). SetEnabled on the returned widget; SWidget polls
    // the attribute each frame and the underlying SSpinBox/SCheckBox/SComboBox
    // visually de-emphasizes when disabled.
    TSharedRef<SWidget> Editor = BuildEditorWidget(Entry);
    Editor->SetEnabled(EnabledAttr);
    Row->AddSlot()
        .FillWidth(1.0f)
        .VAlign(VAlign_Center)
        [
            Editor
        ];

    // Reset arrow. Buttons have no CVar/default to reset to, so skip it for them.
    if (Entry.Widget != EWidgetKind::Button)
    {
        Row->AddSlot()
            .AutoWidth()
            .VAlign(VAlign_Center)
            .Padding(6.0f, 0.0f, 0.0f, 0.0f)
            [
                SNew(SBox)
                .WidthOverride(ResetButtonWidth)
                [
                    SNew(SButton)
                    .ButtonStyle(FAppStyle::Get(), "SimpleButton")
                    .ToolTipText(FText::Format(
                        LOCTEXT("ResetTipFmt", "Reset to {0}"),
                        FText::FromString(Entry.DefaultValueString)))
                    .OnClicked_Lambda([this, CVarNameCopy]() -> FReply
                    {
                        ResetCVarToDefault(CVarNameCopy);
                        return FReply::Handled();
                    })
                    [
                        SNew(SImage)
                        .Image(FAppStyle::Get().GetBrush("PropertyWindow.DiffersFromDefault"))
                    ]
                ]
            ];
    }

    // Engage-text caption for switches.
    if (Entry.bIsSwitch && !Entry.SwitchEngagedText.IsEmpty())
    {
        return SNew(SVerticalBox)
            + SVerticalBox::Slot().AutoHeight() [ Row ]
            + SVerticalBox::Slot()
            .AutoHeight()
            .Padding(LabelColumnWidth + 8.0f, 0.0f, 0.0f, 4.0f)
            [
                SNew(STextBlock)
                .Text(Entry.SwitchEngagedText)
                .ColorAndOpacity(FSlateColor::UseSubduedForeground())
                .AutoWrapText(true)
            ];
    }

    return Row;
}

TSharedRef<SWidget> SSplatRHIControlsPanel::BuildEditorWidget(const FResolvedEntry& Entry)
{
    // Button rows have no CVar — they run a console command on click. Handle before
    // the null-CVar guard below.
    if (Entry.Widget == EWidgetKind::Button)
    {
        const FString Command = Entry.CVarName;
        return SNew(SButton)
            .HAlign(HAlign_Center)
            .Text(Entry.DisplayName)
            .ToolTipText(Entry.Description)
            .OnClicked_Lambda([Command]() -> FReply
            {
                if (IConsoleObject* Obj = IConsoleManager::Get().FindConsoleObject(*Command))
                {
                    if (IConsoleCommand* Cmd = Obj->AsCommand())
                    {
                        Cmd->Execute(TArray<FString>(), nullptr, *GLog);
                    }
                }
                return FReply::Handled();
            });
    }

    IConsoleVariable* CVar = Entry.CVar;
    if (!CVar)
    {
        return SNew(STextBlock).Text(LOCTEXT("MissingCVar", "(unresolved)"));
    }

    switch (Entry.Widget)
    {
    case EWidgetKind::Checkbox:
    {
        return SNew(SCheckBox)
            .IsChecked_Lambda([CVar]()
            {
                return CVar->GetInt() != 0
                    ? ECheckBoxState::Checked
                    : ECheckBoxState::Unchecked;
            })
            .OnCheckStateChanged_Lambda([CVar](ECheckBoxState NewState)
            {
                SetCVarInt(CVar, NewState == ECheckBoxState::Checked ? 1 : 0);
            });
    }

    case EWidgetKind::IntSlider:
    {
        return SNew(SSpinBox<int32>)
            .MinValue(FMath::FloorToInt(Entry.MinValue))
            .MaxValue(FMath::CeilToInt(Entry.MaxValue))
            .MinSliderValue(FMath::FloorToInt(Entry.MinValue))
            .MaxSliderValue(FMath::CeilToInt(Entry.MaxValue))
            .Value_Lambda([CVar]() { return CVar->GetInt(); })
            .OnValueChanged_Lambda([CVar](int32 V) { SetCVarInt(CVar, V); })
            .OnValueCommitted_Lambda(
                [CVar](int32 V, ETextCommit::Type) { SetCVarInt(CVar, V); });
    }

    case EWidgetKind::IntCombo:
    {
        const TArray<TSharedPtr<FText>>* Items = ComboItemsByCVar.Find(Entry.CVarName);
        if (!Items || Items->Num() == 0)
        {
            return SNew(STextBlock).Text(LOCTEXT("EmptyCombo", "(no labels)"));
        }

        const int32 Current = FMath::Clamp(CVar->GetInt(), 0, Items->Num() - 1);
        TSharedPtr<FText> InitialItem = (*Items)[Current];

        // Capture by value so the combo's callbacks own a copy of the pointer.
        return SNew(SComboBox<TSharedPtr<FText>>)
            .OptionsSource(Items)
            .InitiallySelectedItem(InitialItem)
            .OnGenerateWidget_Lambda([](TSharedPtr<FText> Item)
            {
                return SNew(STextBlock).Text(Item.IsValid() ? *Item : FText::GetEmpty());
            })
            .OnSelectionChanged_Lambda(
                [CVar, Items](TSharedPtr<FText> NewItem, ESelectInfo::Type)
                {
                    if (!NewItem.IsValid()) { return; }
                    const int32 Idx = Items->IndexOfByPredicate(
                        [&NewItem](const TSharedPtr<FText>& P) { return P == NewItem; });
                    if (Idx != INDEX_NONE)
                    {
                        SetCVarInt(CVar, Idx);
                    }
                })
            [
                // Closed-state label tracks the CVar live, so an external
                // console set (or a Reset click) updates the displayed text
                // even though the SComboBox's selected-item state is stale.
                SNew(STextBlock)
                .Text_Lambda([CVar, Items]()
                {
                    const int32 Idx = FMath::Clamp(CVar->GetInt(), 0, Items->Num() - 1);
                    const TSharedPtr<FText>& P = (*Items)[Idx];
                    return P.IsValid() ? *P : FText::GetEmpty();
                })
            ];
    }

    case EWidgetKind::FloatSlider:
    {
        return SNew(SSpinBox<float>)
            .MinValue(Entry.MinValue)
            .MaxValue(Entry.MaxValue)
            .MinSliderValue(Entry.MinValue)
            .MaxSliderValue(Entry.MaxValue)
            .Delta(0.0f)  // continuous
            .Value_Lambda([CVar]() { return CVar->GetFloat(); })
            .OnValueChanged_Lambda([CVar](float V) { SetCVarFloat(CVar, V); })
            .OnValueCommitted_Lambda(
                [CVar](float V, ETextCommit::Type) { SetCVarFloat(CVar, V); });
    }

    case EWidgetKind::FloatSpinner:
    default:
    {
        // Unbounded float spinner — typing works, drag works, no min/max clamp.
        return SNew(SSpinBox<float>)
            .Value_Lambda([CVar]() { return CVar->GetFloat(); })
            .OnValueChanged_Lambda([CVar](float V) { SetCVarFloat(CVar, V); })
            .OnValueCommitted_Lambda(
                [CVar](float V, ETextCommit::Type) { SetCVarFloat(CVar, V); });
    }
    }
}

void SSplatRHIControlsPanel::ResetCVarToDefault(FString CVarName)
{
    for (const FResolvedEntry& E : Entries)
    {
        if (E.CVarName == CVarName && E.CVar)
        {
            E.CVar->Set(*E.DefaultValueString, ECVF_SetByConsole);
            return;
        }
    }
}

#undef LOCTEXT_NAMESPACE
