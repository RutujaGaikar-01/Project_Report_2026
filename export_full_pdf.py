import os
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from playwright.sync_api import sync_playwright
from pypdf import PdfReader, PdfWriter

CANDIDATE_PAGES = [
    ("Cover Page & Table of Contents", "index.html"),
    ("Acknowledgment & AI Declaration", "front/acknowledgment.html"),
    ("Executive Summary", "front/summary.html"),
    ("Introduction", "front/introduction.html"),
] + [
    (f"Chapter {i:02d}", f"chapters/ch{i:02d}.html") for i in range(1, 18)
] + [
    ("Conclusion & Future Scope", "front/conclusion.html"),
]

PAGES = [(title, path) for title, path in CANDIDATE_PAGES if os.path.exists(path)]

ZERO_LOSS_PRINT_CSS = """
@media print {
  .topbar, .cover-btn, .page-nav-footer, footer { display: none !important; }
  body { background: #ffffff !important; -webkit-print-color-adjust: exact !important; print-color-adjust: exact !important; }
  pre, code { white-space: pre-wrap !important; word-wrap: break-word !important; overflow-x: visible !important; font-size: 9pt !important; }
  img, svg, canvas, iframe { max-width: 100% !important; break-inside: avoid !important; page-break-inside: avoid !important; }
  .section-box, .output-analysis, .ai-disclosure-box, table, figure { break-inside: avoid; page-break-inside: avoid; }
  h1, h2, h3, h4 { break-after: avoid; page-break-after: avoid; }
}
"""

class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

def start_local_server():
    handler = partial(QuietHandler, directory=os.getcwd())
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, port

def main():
    os.makedirs("temp_pdfs", exist_ok=True)
    server, port = start_local_server()
    base_url = f"http://127.0.0.1:{port}"
    rendered = []
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="msedge")
            page = browser.new_page(viewport={"width": 1200, "height": 900})
            for idx, (title, rel_path) in enumerate(PAGES, start=1):
                url = f"{base_url}/{rel_path}"
                print(f"[{idx}/{len(PAGES)}] Rendering {title} ({rel_path})...", flush=True)
                page.goto(url, wait_until="load", timeout=60000)
                page.add_style_tag(content=ZERO_LOSS_PRINT_CSS)
                page.evaluate("""
                    async () => {
                        const imgs = Array.from(document.images);
                        await Promise.all(imgs.map(img =>
                            img.complete ? Promise.resolve() : new Promise(res => { img.onload = img.onerror = res; })
                        ));
                        if (window.MathJax && window.MathJax.typesetPromise) {
                            await window.MathJax.typesetPromise();
                        }
                    }
                """)
                page.wait_for_timeout(2000)
                out_pdf = f"temp_pdfs/part_{idx:02d}.pdf"
                page.pdf(
                    path=out_pdf,
                    format="A4",
                    print_background=True,
                    margin={"top": "12mm", "bottom": "12mm", "left": "12mm", "right": "12mm"},
                    display_header_footer=True,
                    header_template="<div></div>",
                    footer_template='<div style="font-size:8px; color:#64748b; width:100%; text-align:center;">Reinforcement Learning Project Report 2026 &bull; ICT Mumbai | Page <span class="pageNumber"></span> of <span class="totalPages"></span></div>',
                )
                rendered.append((title, out_pdf))
            browser.close()
    finally:
        server.shutdown()

    writer = PdfWriter()
    current_page = 0
    for title, pdf_path in rendered:
        reader = PdfReader(pdf_path)
        writer.add_outline_item(title, current_page)
        for p_obj in reader.pages:
            writer.add_page(p_obj)
        current_page += len(reader.pages)

    output_name = "RL_Project_Report_2026_Complete.pdf"
    with open(output_name, "wb") as f:
        writer.write(f)
    print(f"\nSuccess! Created '{output_name}' ({current_page} total pages, {len(rendered)} sections).", flush=True)

if __name__ == "__main__":
    main()
