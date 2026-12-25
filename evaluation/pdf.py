"""Refresh standalone versions of Table 3 and Appendix A1 from the checked paper exports."""
from pathlib import Path
import csv
def export(D):
    C=D/'compact'
    C.mkdir(exist_ok=True)
    def save(name,rows):
        with (C/name).open('w',encoding='utf-8-sig',newline='') as fp:
            w=csv.DictWriter(fp,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    with (D/'ablation-results.csv').open(encoding='utf-8-sig') as fp:
        results=list(csv.DictReader(fp))
    assert len(results)==50
    fields='LA FR-T P-T tables FR-C R-C P-C predicted'.split()
    names=['LA','FR-T','P-T','#Tables','FR-C','R-C','P-C','#Cols']
    body=[]; appendix=[]
    for row in results:
        v=row['variant']
        data=dict(ID=v,setting=row['setting'])
        for key,col in zip(fields,names):
            value=row[key if v=='Full' else 'delta_'+key]
            if (v.startswith('T') and key=='LA') or (v.startswith('C') and key in fields[:4]):
                assert abs(float(value))<1e-10
                value='·'
            data[col]=value
        if row['dataset']=='All':body.append(data)
        else:appendix.append(dict(dataset=row['dataset'],**data))
    assert len(body)==10 and len(appendix)==40
    save('main-design.csv',body)
    save('table3.csv',body)
    save('appendix-a1.csv',appendix)
    style,_,_,t3,a1=(D/'HybridLink.html').read_text().split('<section>')
    style=style.replace('section:nth-child(2)','section.unused').replace('section:nth-child(3)','section.body').replace('section:nth-child(4)','section.app').replace('section:nth-child(n+3)','section')
    style=style.replace('</style>','@page short{size:1580px 810px;margin:37px}section.body{page:short}</style>')
    page=style+'<section class="body">'+t3
    (C/'main-design.html').write_text(page+'</html>')
    (C/'preview.html').write_text(page+'<section class="app">'+a1)

    from playwright.sync_api import sync_playwright
    with sync_playwright() as driver:
        browser=driver.chromium.launch(headless=True)
        page=browser.new_page()
        def render(src, dst, pages=None):
            page.goto(src.resolve().as_uri())
            page.evaluate("document.fonts.ready")
            page.pdf(path=str(dst), print_background=True, prefer_css_page_size=True, page_ranges=pages)
        render(D/'HybridLink.html',D/'HybridLink.pdf')
        render(D/'HybridLink.html',D/'main.pdf','1')
        render(D/'HybridLink.html',D/'appendix.pdf','2')
        render(C/'main-design.html',C/'HybridLink-Table3.pdf')
        render(C/'preview.html',C/'HybridLink-ablation.pdf')
        browser.close()
