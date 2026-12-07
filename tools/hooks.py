"""Generate navigation, library and home collections directly from the files."""
import hashlib
import html
import json
import posixpath
import re
from datetime import date
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

import yaml
from mkdocs.plugins import event_priority
from mkdocs.utils import get_relative_url

ROOT = Path(__file__).resolve().parents[1]
SECTIONS = [('课程笔记', '课程笔记', 'NOTES', '{ }', '从数学到计算机，给知识搭一个框架。'),
            ('Paper', '论文阅读', 'RESEARCH', '∑', '走进论文里的方法，也追问背后的为什么。'),
            ('比赛', '竞赛手记', 'PROJECTS', '↗', '从一道问题出发，在实践里寻找答案。'),
            ('blog', '生活随笔', 'JOURNAL', '✳', '技术之外，留一点空间给生活和自己。')]
RECORDS = []
UNGROUPED = '未分组'
NUMERALS = str.maketrans('一二三四五六七八九', '123456789')


def group_of(path, section, category):
    """Third-level category: the first folder under the section, or the post category."""
    if section == 'blog':
        return category
    parts = Path(path).relative_to(section).parts
    # `Paper/VAE/index.md` is an article folder itself, not a category.
    return parts[0] if len(parts) > 2 else UNGROUPED


def group_order(name):
    # 大一 < 大二上 < 大二下 < 大三上 …; ungrouped articles come last.
    return (name == UNGROUPED, name.translate(NUMERALS).casefold())


def groups(records):
    counts = {}
    for record in records:
        counts[record['group']] = counts.get(record['group'], 0) + 1
    return sorted(counts.items(), key=lambda item: group_order(item[0]))


def section_url(key):
    """Sections are browsed in the library; the blog keeps its own index."""
    return 'blog/' if key == 'blog' else 'library/?category=' + quote(key)


def metadata(path):
    text = Path(path).read_text(encoding='utf-8-sig')
    meta = {}
    body = text
    if text.startswith('---\n'):
        _, front, body = text.split('---', 2)
        meta = yaml.safe_load(front) or {}
    heading = re.search(r'^#\s+(.+)$', body, re.M)
    folder = Path(path).parent
    # Legacy `X/i.md` notes now live at `X/i/index.md`; name them after `X`.
    if Path(path).stem == 'index' and folder.name == 'i':
        folder = folder.parent
    fallback = folder.name if Path(path).stem in {'index', 'i'} else Path(path).stem
    return meta, str(meta.get('title') or (heading[1].strip() if heading else fallback)), body


def leaves(items):
    for item in items:
        if isinstance(item, str):
            yield item
        elif isinstance(item, dict):
            for value in item.values():
                yield from leaves(value if isinstance(value, list) else [value])


def tree(paths, prefix=''):
    result = []
    groups = {}
    for path in sorted(paths):
        remainder = path[len(prefix):]
        if '/' not in remainder:
            result.append(path)
        else:
            folder = remainder.split('/')[0]
            groups.setdefault(folder, []).append(path)
    for folder, children in groups.items():
        if len(children) == 1 and children[0].endswith('/index.md'):
            result.append({folder: children[0]})
        else:
            result.append({folder: tree(children, prefix + folder + '/')})
    return result


def versioned(items, docs):
    """Add a content hash to local scripts and styles.

    GitHub Pages lets browsers cache files for 10 minutes; a new page must not
    run with last version's script.
    """
    output = []
    for item in items:
        path = str(getattr(item, 'path', item))
        file = docs / path
        if '://' not in path and '?' not in path and file.is_file():
            path += '?v=' + hashlib.sha256(file.read_bytes()).hexdigest()[:10]
            if isinstance(item, str):
                item = path
            else:
                item.path = path
        output.append(item)
    return output


def on_config(config):
    docs = Path(config.docs_dir)
    existing = {path.relative_to(docs).as_posix() for path in docs.rglob('*.md')}
    curated = yaml.safe_load((ROOT / 'config/navigation.yml').read_text(encoding='utf-8'))['nav']

    def prune(items):
        output = []
        for item in items:
            if isinstance(item, str):
                if item in existing:
                    output.append(item)
            else:
                for label, value in item.items():
                    children = prune(value if isinstance(value, list) else [value])
                    if children:
                        output.append({label: children if isinstance(value, list) else children[0]})
        return output

    # The original sequence and article titles are preserved within each section.
    nav = [{'首页': 'index.md'}, {'文档库': 'library/index.md'}, {'随笔': ['blog/index.md']}]
    legacy = dict(pair for item in curated if isinstance(item, dict) for pair in item.items())
    for key, label, old_label in [('课程笔记', '课程笔记', 'Notes'), ('Paper', '论文阅读', 'Thesis'), ('比赛', '竞赛手记', 'Contests')]:
        items = prune(legacy.get(old_label, []))
        covered = set(leaves(items))
        missing = [path for path in existing if path.startswith(key + '/') and path not in covered]
        items.extend(tree(missing, key + '/'))
        nav.append({label: items})
    reserved = set(leaves(nav)) | {'about/index.md'}
    other = [path for path in existing if path not in reserved and not path.startswith(('blog/',))]
    if other:
        nav.append({'更多记录': tree(other)})
    nav.append({'关于': 'about/index.md'})
    config.nav = nav
    config.extra_javascript = versioned(config.extra_javascript, docs)
    config.extra_css = versioned(config.extra_css, docs)
    return config


@event_priority(-100)
def on_files(files, config):
    global RECORDS
    RECORDS = []
    # The blog plugin temporarily marks posts as excluded, so include every level;
    # drafts are still skipped below through their metadata.
    for file in files.documentation_pages(inclusion=lambda level: True):
        path = file.src_uri
        section = next((key for key, *_ in SECTIONS if path.startswith(key + '/')), None)
        if not section or (section == 'blog' and not path.startswith('blog/posts/')):
            continue
        # Synthetic blog archives/categories aren't source documents.
        if not (Path(config.docs_dir) / path).is_file():
            continue
        meta, title, body = metadata(file.abs_src_path)
        if meta.get('draft') or path in {f'{key}/index.md' for key, *_ in SECTIONS}:
            continue
        stamp = meta.get('date', '')
        if isinstance(stamp, dict):
            stamp = stamp.get('created', '')
        categories = meta.get('categories') or [dict((row[0], row[1]) for row in SECTIONS)[section]]
        category = str(categories[0])
        RECORDS.append({'path': path, 'title': title, 'url': file.url, 'section': section, 'date': str(stamp), 'category': category, 'group': group_of(path, section, category), 'search': (title + ' ' + path + ' ' + ' '.join(map(str, meta.get('tags', [])))).lower()})
    collections = []
    for key, name, en, symbol, description in SECTIONS:
        collections.append({'name': name, 'en': en, 'symbol': symbol, 'description': description, 'url': section_url(key), 'count': sum(record['section'] == key for record in RECORDS)})
    config.extra['collections'] = collections
    config.extra['recent_posts'] = sorted((record for record in RECORDS if record['section'] == 'blog'), key=lambda r: r['date'], reverse=True)[:3]
    return files


def redirects():
    file = ROOT / 'config/redirects.yml'
    if not file.exists():
        return {}
    data = yaml.safe_load(file.read_text(encoding='utf-8')) or {}
    return {str(old).strip('/'): str(new).strip('/') for old, new in (data.get('redirects') or {}).items()}


def on_post_build(config):
    """Keep moved articles' old URLs working with small redirect pages."""
    site = Path(config.site_dir)
    for old, new in redirects().items():
        page = site / old / 'index.html'
        if page.exists():  # a real page lives here again
            continue
        relative = quote(posixpath.relpath(new, old) + '/', safe='/')
        canonical = html.escape((config.site_url or '/').rstrip('/') + '/' + quote(new, safe='/') + '/', quote=True)
        target = html.escape(relative, quote=True)
        page.parent.mkdir(parents=True, exist_ok=True)
        page.write_text(
            '<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>页面已移动</title>'
            f'<meta name="robots" content="noindex"><link rel="canonical" href="{canonical}">'
            f'<meta http-equiv="refresh" content="0; url={target}">'
            f'<script>location.replace({json.dumps(relative)}+location.search+location.hash)</script>'
            f'</head><body><p>页面已移动到 <a href="{target}">新地址</a>。</p></body></html>\n', encoding='utf-8')


def on_page_markdown(markdown, page, config, files):
    path = page.file.src_uri
    if path.startswith('blog/posts/'):
        # MkDocs rewrites Markdown image URLs, but raw HTML image URLs need
        # their own rebasing after the blog plugin assigns the dated post URL.
        pattern = re.compile(r'(?P<prefix>\b(?:src|href)\s*=\s*["\'])(?P<url>[^"\']+)(?P<suffix>["\'])', re.I)
        def rebase_html(match):
            parts = urlsplit(match['url'])
            if parts.scheme or parts.netloc or not parts.path:
                return match[0]
            target_path = posixpath.normpath(posixpath.join(posixpath.dirname(path), unquote(parts.path)))
            target = files.get_file_from_path(target_path)
            if not target:
                return match[0]
            url = get_relative_url(target.url, page.url)
            if parts.fragment:
                url += '#' + parts.fragment
            return match['prefix'] + url + match['suffix']
        markdown = pattern.sub(rebase_html, markdown)
    if path == 'library/index.md':
        escape = html.escape
        output = ['<div data-library>', '<label for="library-search">按标题、路径或标签查找</label>', '<input id="library-search" class="library-search" data-library-search type="search" placeholder="试试：操作系统、Diffusion、数学建模…" autocomplete="off">', '<div class="library-filters" role="group" aria-label="文档分类">', '<button class="library-filter" type="button" data-category="all" aria-pressed="true">全部</button>']
        for key, name, *_ in SECTIONS:
            output.append(f'<button class="library-filter" type="button" data-category="{key}" aria-pressed="false">{name}</button>')
        output.append('</div>')
        for key, name, *_ in SECTIONS:
            # Shown by library.js once the matching section is selected.
            output.append(f'<div class="library-filters library-subfilters" role="group" aria-label="{name}子分类" data-subfilters="{key}" hidden>')
            output.append('<button class="library-filter" type="button" data-group="all" aria-pressed="true">全部</button>')
            for group, count in groups(r for r in RECORDS if r['section'] == key):
                output.append(f'<button class="library-filter" type="button" data-group="{escape(group, quote=True)}" aria-pressed="false">{escape(group)}<span class="library-filter-count">{count}</span></button>')
            output.append('</div>')
        output.extend([f'<p class="library-count" data-library-count role="status" aria-live="polite">{len(RECORDS)} 篇文档</p>', '<ul class="library-list">'])
        for record in sorted(RECORDS, key=lambda r: (r['section'], r['path'])):
            url = get_relative_url(record['url'], page.url)
            edit = config.repo_url.rstrip('/') + '/edit/main/docs/' + quote(record['path'], safe='/')
            output.append(f'<li class="library-item" data-library-item data-section="{record["section"]}" data-group="{escape(record["group"], quote=True)}" data-search="{escape(record["search"], quote=True)}"><div><a class="library-item-title" href="{escape(url, quote=True)}">{escape(record["title"])}</a><div class="library-item-path">{escape(record["path"])}</div></div><a class="library-item-edit" href="{edit}" target="_blank" rel="noopener">编辑 ↗</a></li>')
        output.extend(['</ul>', '<p class="library-empty" data-library-empty hidden>没有匹配的文档。试试其他关键词或切换分类。</p>', '</div>'])
        return markdown + '\n\n' + '\n'.join(output)
    if path in {'课程笔记/index.md', 'Paper/index.md', '比赛/index.md'}:
        key = path.split('/')[0]
        records = [record for record in RECORDS if record['section'] == key]
        # Old section URLs open the library on that section; the list below
        # stays as a fallback without JavaScript.
        library = get_relative_url('library/', page.url) + '?category=' + quote(key)
        markdown += f'\n\n<script>location.replace({json.dumps(library)})</script>\n'
        markdown += f'\n<p><a href="{html.escape(library, quote=True)}">在文档库中按分类浏览 →</a></p>\n'
        markdown += '\n\n## 全部记录\n'
        for group, _ in groups(records):
            markdown += f'\n### {group}\n\n'
            for record in sorted((r for r in records if r['group'] == group), key=lambda r: r['path']):
                relative = Path(record['path']).relative_to(key).as_posix()
                markdown += f'- [{record["title"]}](<{relative}>)\n'
        return markdown
    return markdown
