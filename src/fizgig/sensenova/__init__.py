"""SenseNova U1.6 (MoT) — this family's driver and model code.

The description is ``families/sensenova_u16.py``; this package is the model side, the way
``minimax/`` is MiniMax H3's. U1.6 ships as ONE file holding both halves of a "mixture of
transformers": each of its 42 layers carries two parameter sets of identical shape, and the plain
one is the text side — its per-layer prefix K/V condition every DiT layer — while the set carrying
the ``_mot_gen`` marker is the DiT, 8.1669 B on the generation side, measured by building the
module. That two-way split is all the name claims: a layer runs one set or the other
according to which side of the model its token sits on, with no router and no gate picking between
them, and the census behind that reading is ``checks/sensenova_u16_dit_names.txt``. ``branches.py``
owns the rules that tell the halves apart, and nothing else in the repo states them.
"""
