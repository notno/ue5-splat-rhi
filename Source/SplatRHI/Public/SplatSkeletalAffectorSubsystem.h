#pragma once

#include "CoreMinimal.h"
#include "Subsystems/WorldSubsystem.h"
#include "SplatSkeletalAffectorSubsystem.generated.h"

class USplatSkeletalAffectorComponent;

// SplatGrowth/Affectors Step (d) Skeletal Bridge — per-UWorld registry of the
// skeletal-affector components in the level. A USplatSkeletalAffectorComponent on a
// character registers here on BeginPlay and unregisters on EndPlay; every berry's
// UReactiveSplatComponent::TickComponent queries GetComponents() each frame to
// discover which characters to react to. This inverts the affector config point from
// the berry (the AffectorActors list) to the character, so one character drives many
// berries (see docs/adr/0002-skeletal-affectors-via-world-subsystem-registry.md).
//
// Entries are weak pointers: a component destroyed without a clean EndPlay leaves a
// stale slot, but GetComponents() compacts those out, so a missed unregister never
// dangles. The subsystem is created automatically for every UWorld (game + editor).
UCLASS()
class SPLATRHI_API USplatSkeletalAffectorSubsystem : public UWorldSubsystem
{
    GENERATED_BODY()

public:
    void Register(USplatSkeletalAffectorComponent* Component);
    void Unregister(USplatSkeletalAffectorComponent* Component);

    // Live registered components, with any stale (GC'd / unregistered) weak refs
    // compacted out. Non-const because it prunes the backing array as a side effect.
    TArray<USplatSkeletalAffectorComponent*> GetComponents();

private:
    TArray<TWeakObjectPtr<USplatSkeletalAffectorComponent>> Registered;
};
