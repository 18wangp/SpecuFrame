"""Remove web addresses from executor-bound Help, retaining source-name labels."""
import re


# One nested parenthesis level covers common Wikipedia/article URLs. The bare
# URL pass also removes addresses from unsupported Markdown shapes.
_DEST = r'(?:[^\s()<>"]|\([^\s()<>]*\))*'
_LINK = re.compile(
    r'!?\[([^\]\n]*)\]\(\s*<?(?:https?://|//|www\.)' + _DEST +
    r'>?(?:\s+["\'][^\n]*?["\'])?\s*\)', re.I)
_URL = re.compile(r'(?:https?://|www\.)[^\s<>"\'，。；！？、（）【】]+', re.I)
_DOMAIN = re.compile(
    r'(?<![a-z0-9_@./-])(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+'
    r'(?:com|cn|net|org|edu|gov|io|ai|co|hk|uk|tv|info|xyz|me)'
    r'(?![a-z0-9_.-])(?::\d+)?(?:/[^\s<>"\'，。；！？、（）【】]*)?', re.I)
_REFERENCE = re.compile(
    r'^\s*\[([^\]\n]+)\]:\s*(?:<?(?:https?://|www\.)[^\n]*)$', re.I | re.M)


def without_web_links(text: str) -> str:
    """No model call; do not run this on tool arguments or original helper logs."""
    references = set()
    def reference(match):
        references.add(match[1].casefold())
        return ''
    cleaned = _REFERENCE.sub(reference, text)
    if references:
        cleaned = re.sub(r'\[([^\]\n]+)\]\[([^\]\n]*)\]',
                         lambda m: m[1] if (m[2] or m[1]).casefold() in references else m[0], cleaned)
    cleaned = _LINK.sub(lambda m: m[1], cleaned)
    cleaned = re.sub(r'<a\b[^>]*href\s*=\s*["\']https?://[^>]*>(.*?)</a>',
                     r'\1', cleaned, flags=re.I | re.S)
    # Keep sentence punctuation outside bare links; empty wrappers are cleaned below.
    cleaned = _URL.sub(lambda m: m[0][len(m[0].rstrip('.,;:!?)]}')):], cleaned)
    cleaned = _DOMAIN.sub(lambda m: m[0][len(m[0].rstrip('.,;:!?)]}')):], cleaned)
    if cleaned != text:
        cleaned = re.sub(r'\(\s*\)|（\s*）|<\s*>|\[\s*\]', '', cleaned)
        cleaned = re.sub(r'[ \t]{2,}', ' ', cleaned).strip()
    return cleaned
