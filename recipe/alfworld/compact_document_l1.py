from recipe.alfworld import compact_l1
from recipe.alfworld.compact_l1 import evolve, reflector


async def analyses(model, phase, output, task_ids=None):
    return await compact_l1.analyses(model, phase, output, task_ids=task_ids, intermediate_documents=True)
