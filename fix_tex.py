#!/usr/bin/env python3
import re
import sys
from pathlib import Path

def replace_citations(tex_content: str) -> str:
    # Pattern matches \cite{...} with optional whitespace
    pattern = re.compile(r'\\cite\s*\{([^}]*)\}')
    
    def repl(match):
        keys = [k.strip() for k in match.group(1).split(',')]
        replaced = ', '.join(f"\\citeauthor{{{k}}} \\citeyear{{{k}}}" for k in keys)
        return f" ({replaced})"
    
    return pattern.sub(repl, tex_content)

def main():
    if len(sys.argv) < 2:
        print("Usage: python replace_cite.py input.tex [output.tex]")
        sys.exit(1)

    infile = Path(sys.argv[1])
    outfile = Path(sys.argv[2]) if len(sys.argv) > 2 else infile.with_name(infile.stem + "_replaced.tex")

    tex = infile.read_text(encoding="utf-8")
    new_tex = replace_citations(tex)
    outfile.write_text(new_tex, encoding="utf-8")

    print(f"Replaced citations written to {outfile}")

if __name__ == "__main__":
    main()
