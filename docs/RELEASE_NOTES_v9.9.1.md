# Fizgig v9.9.1: Compile Blocks with masked training works on pods

**Compile Blocks no longer stops masked runs on a pod.** With masked training and "Outside the mask, keep the model's own picture" on, a compiled run failed at its first step with "InvalidCxxCompiler: No working C++ compiler found". That setting runs an extra pass each step with the LoRA off, and PyTorch's compiler handled the changing LoRA strength on the CPU, which needs a C++ compiler the pod image doesn't have. Each value is now compiled on its own, so everything stays on the GPU. Reproduced on an RTX PRO 4500 pod and fixed with the same settings, with gradient checkpointing on and off. (#414, thanks @rsccooperinc and @CoreyCorza)

**A LoKR run's summary shows its LoKR factor.** The run card's Network line showed the rank and alpha boxes, which a LoKR run doesn't use; it now shows the factor it trained with. (#417, thanks @tommyjohn81)

**To update:** run the updater as usual.
