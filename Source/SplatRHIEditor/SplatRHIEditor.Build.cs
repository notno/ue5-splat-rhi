// Copyright Epic Games, Inc. All Rights Reserved.

using UnrealBuildTool;

public class SplatRHIEditor : ModuleRules
{
	public SplatRHIEditor(ReadOnlyTargetRules Target) : base(Target)
	{
		PCHUsage = ModuleRules.PCHUsageMode.UseExplicitOrSharedPCHs;

		PublicDependencyModuleNames.AddRange(
			new string[]
			{
				"Core",
				"CoreUObject",
				"Engine",
				"SplatRHI",
			});

		PrivateDependencyModuleNames.AddRange(
			new string[]
			{
				"UnrealEd",
				"AssetTools",
				"Slate",
				"SlateCore",
				"InputCore",
				"WorkspaceMenuStructure",
				"EditorFramework",
			});
	}
}
