#include "SplatSkeletalAffectorSubsystem.h"
#include "SplatSkeletalAffectorComponent.h"

void USplatSkeletalAffectorSubsystem::Register(USplatSkeletalAffectorComponent* Component)
{
    if (Component)
    {
        Registered.AddUnique(Component);
    }
}

void USplatSkeletalAffectorSubsystem::Unregister(USplatSkeletalAffectorComponent* Component)
{
    if (Component)
    {
        Registered.RemoveSingleSwap(Component);
    }
}

TArray<USplatSkeletalAffectorComponent*> USplatSkeletalAffectorSubsystem::GetComponents()
{
    TArray<USplatSkeletalAffectorComponent*> Out;
    Out.Reserve(Registered.Num());
    for (int32 i = Registered.Num() - 1; i >= 0; --i)
    {
        if (USplatSkeletalAffectorComponent* C = Registered[i].Get())
        {
            Out.Add(C);
        }
        else
        {
            Registered.RemoveAtSwap(i, EAllowShrinking::No);
        }
    }
    return Out;
}
