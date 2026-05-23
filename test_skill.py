import sys
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, '.')
from agent.skill_loader import load_skill

skill = load_skill('lead-scoring-followup')
print("name:", skill['name'])
print("version:", skill['metadata'].get('version'))
print("tools:", skill['metadata'].get('tools_required'))
print("grounding:", skill['metadata'].get('llm_grounding'))
print("prompt_versions:", skill['metadata'].get('prompt_versions'))
print("body length:", len(skill['body']), "chars")
