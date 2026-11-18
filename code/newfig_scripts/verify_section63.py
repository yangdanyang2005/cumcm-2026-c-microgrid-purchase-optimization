"""Read-only verification of the revised section, figures, and protected files."""
from pathlib import Path
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / 'paper/build_6_3'
current = (ROOT / 'paper/example.tex').read_text(encoding='utf-8')
before = (BUILD / 'example_before_6_3.tex').read_text(encoding='utf-8')
def parts(tex):
    start = tex.index(r'\subsection{求解结果与分析}', tex.index(r'\section{问题三：'))
    end = tex.index(r'\section{问题四：', start)
    return tex[:start], tex[start:end], tex[end:]

pre, section, post = parts(current)
old_pre, old_section, old_post = parts(before)
assert pre == old_pre and post == old_post, 'Out-of-scope text edit'
assert section.count(r'\begin{table}') == 4
assert section.count(r'\begin{figure}') == 5
assert section.count(r'\subsection') == 1
assert not any(x in section for x in [r'\resizebox', r'\scriptsize', 'TODO', 'XXX', '待补充'])
assert section.count(r'\renewcommand{\arraystretch}{1.24}') == 2
assert section.count(r'\setlength{\arrayrulewidth}{0.4pt}') == 2
assert section.count(r'\zihao{5}') == 6
references = re.findall(r'\\(?:eqref|ref)\{([^}]+)\}', current)
labels = re.findall(r'\\label\{([^}]+)\}', current)
assert len(labels) == len(set(labels)), 'Duplicate labels'
assert not set(references) - set(labels), 'Undefined references in source'

protected = json.loads((BUILD/'protected_before.json').read_text(encoding='utf-8-sig'))
old_figures = json.loads((BUILD/'figures_before.json').read_text(encoding='utf-8-sig'))
protected_now = {str(p.resolve()) for folder in ['data','results','支撑材料','code']
                 for p in (ROOT/folder).rglob('*') if p.is_file()
                 and not p.is_relative_to(ROOT/'code/newfig_scripts')}
assert protected_now == {str(Path(item['path']).resolve()) for item in protected}, 'Protected directory inventory changed'
for item in protected + old_figures:
    path = Path(item['path'])
    assert path.exists(), f'Missing original: {path}'
    assert hashlib.sha256(path.read_bytes()).hexdigest().upper() == item['hash'].upper(), f'Changed original: {path}'

figure_refs = re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}', current)
resolved = []
for ref in figure_refs:
    options = [ROOT/'paper'/ref, ROOT/'paper/figures'/ref]
    candidates = [p for p in options if p.is_file()]
    assert candidates, f'Image missing: {ref}'
    path = candidates[0].resolve()
    assert path.is_relative_to((ROOT/'paper/figures').resolve()), f'Image outside figures: {ref}'
    resolved.append(str(path.relative_to(ROOT)))
new_refs = re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}', section)
assert all(re.search(r'_(Fres|changed|new|free)\.pdf$', p) for p in new_refs)
copies = [('results/figures/fig_p3_weight.pdf','paper/figures/fig_p3_weight_Fres.pdf'),
          ('results/value/figures/fig_value_regret_p3.pdf','paper/figures/fig_value_regret_p3_Fres.pdf')]
for src,dst in copies:
    assert (ROOT/src).read_bytes() == (ROOT/dst).read_bytes()
original_image_paths = {str(Path(item['path']).resolve()) for item in old_figures}
new_images = [p for p in (ROOT/'paper/figures').iterdir() if p.is_file() and str(p.resolve()) not in original_image_paths]
assert all(re.search(r'_(Fres|changed|new|free)\.(pdf|png)$',p.name) for p in new_images), 'Unclassified image suffix'
data = json.loads((ROOT/'results/problem3_adaptive.json').read_text(encoding='utf-8'))
for metric in data['metrics'].values():
    for key,scale,prec in [('cost',1e4,3),('emergency_kwh',1,1),('plan_kwh',1e4,3),('adj_kwh',1e4,3)]:
        assert f'{metric[key]/scale:.{prec}f}' in section
for day in data['paper'].values():
    for key,value in day['table1'].items():
        if '-' in key or key in ['全天购电量','全天购电费']:
            assert f'{value:.3f}' in section
    assert f"{day['weight']:.3f}" in section
    for block in day['table2']['blocks']:
        assert f"{block['charge']:.1f}" in section and f"{block['discharge']:.1f}" in section
    for key in ['s0','sT']:
        assert f"{day['table2'][key]:.1f}" in section
    for period,value in day['table3']:
        assert period.replace('-','--') in section and f'{value:.3f}' in section
summary = {'section_scope':'6.3 only','tables':4,'figures':5,
           'original_protected_files_unchanged':len(protected),
           'original_figures_unchanged':len(old_figures),
           'protected_directory_inventory_unchanged':True,
           'new_images_all_have_required_suffix':True,
           'all_graphics_resolve_inside_paper_figures':True,
           'section_figures':new_refs,'all_resolved_figure_paths':resolved,
           'original_table_results_preserved':True,
           'no_6_4_added':True,'source_references_resolved':True}
(BUILD/'verification.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False,indent=2))
