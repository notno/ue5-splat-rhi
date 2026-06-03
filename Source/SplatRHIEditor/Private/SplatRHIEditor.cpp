#include "SplatRHIEditor.h"

#include "Modules/ModuleManager.h"
#include "Framework/Docking/TabManager.h"
#include "Widgets/Docking/SDockTab.h"
#include "Styling/AppStyle.h"
#include "WorkspaceMenuStructure.h"
#include "WorkspaceMenuStructureModule.h"

#include "Widgets/SSplatRHIControlsPanel.h"

#define LOCTEXT_NAMESPACE "SplatRHIEditor"

static const FName SplatRHIControlsTabName("SplatRHIControls");

void FSplatRHIEditorModule::StartupModule()
{
    // Register the panel as a nomad tab so it can be spawned from
    // Window > Tools > SplatRHI Controls, and remembered across editor sessions.
    FGlobalTabmanager::Get()
        ->RegisterNomadTabSpawner(
            SplatRHIControlsTabName,
            FOnSpawnTab::CreateRaw(this, &FSplatRHIEditorModule::SpawnControlsTab))
        .SetDisplayName(LOCTEXT("SplatRHIControlsTab", "SplatRHI Controls"))
        .SetTooltipText(LOCTEXT("SplatRHIControlsTabTip",
            "Live-tunable Slate panel for every r.SplatRHI.* console variable."))
        .SetGroup(WorkspaceMenu::GetMenuStructure().GetToolsCategory())
        .SetIcon(FSlateIcon(FAppStyle::GetAppStyleSetName(), "Icons.Settings"));
}

void FSplatRHIEditorModule::ShutdownModule()
{
    if (FSlateApplication::IsInitialized())
    {
        FGlobalTabmanager::Get()->UnregisterNomadTabSpawner(SplatRHIControlsTabName);
    }
}

TSharedRef<SDockTab> FSplatRHIEditorModule::SpawnControlsTab(const FSpawnTabArgs& /*Args*/)
{
    return SNew(SDockTab)
        .TabRole(ETabRole::NomadTab)
        [
            SNew(SSplatRHIControlsPanel)
        ];
}

#undef LOCTEXT_NAMESPACE

IMPLEMENT_MODULE(FSplatRHIEditorModule, SplatRHIEditor)
