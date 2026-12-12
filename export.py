"""Build a standalone viewer with local photo editing."""
from pathlib import Path
import base64,re,sys,json
import app
from urllib.parse import quote
from html import escape

def export(folder,dest):
    app.ROOT=folder.resolve().parent
    response=app.app.test_client().get('/',query_string={'run':folder.name})
    assert response.status_code==200
    html=response.get_data(as_text=True)
    def uri(path,kind):
        return 'data:'+kind+';base64,'+base64.b64encode(path.read_bytes()).decode()
    images={p.name:uri(p,'image/png') for p in folder.glob('*.png') if re.fullmatch(r'\d+(-diff|-mask)?',p.stem)}
    files={p.name:uri(p,'text/csv') for p in folder.glob('*.csv')}
    html=html.replace('<link rel="stylesheet" href="/static/style.css">','<style>'+Path('static/style.css').read_text(encoding='utf8')+'</style>')
    html=re.sub(r'<button class="primary" onclick=.*?</button>','<a class="primary source" href="https://github.com/omushani/causal-consistency-vlm">View on GitHub ↗</a>',html)
    html=re.sub(r'<label>Sequence<select.*?</label>',lambda _: '<b class="sample">'+escape(folder.name)+'</b>',html)
    html=re.sub(r'<form method="post".*?</form>','',html)
    html=re.sub(r'<dialog id="upload">.*?</dialog>','',html,flags=re.S)
    html=html.replace('Pretrained inference needs the research installation and an initial model download.','Open the Python app to run other models.')
    html=html.replace('href="/files/'+quote(folder.name)+'/sequence.json" download','href="'+uri(folder/'sequence.json','application/json')+'" download="sequence.json"')
    js=Path('static/lab.js').read_text(encoding='utf8').split('function preview')[0]
    js=js.replace("base+index+(compare?'':view.value)+'.png'","embedded[index+(compare?'':view.value)+'.png']").replace("base+key+'.csv'","embedded[key+'.csv']; $('#csv').download=key+'.csv'")
    for k,v in images.items(): html=html.replace('src="/files/'+quote(folder.name)+'/'+k+'"','src="'+v+'"')
    js=js.replace("base+(index-1)+'.png'", "embedded[(index-1)+'.png']")
    html=html.replace('<div class="row info">',Path('static/photo.html').read_text(encoding='utf8')+'<div class="row info">')
    js+="\nconst coffeeURL='data:image/jpeg;base64,"+Path('static/coffee.b64').read_text().strip()+"';\n"
    js+=Path('static/photo.js').read_text(encoding='utf8')
    js+='\nconst workerSource='+json.dumps(Path('static/segment-worker.js').read_text(encoding='utf8'))+';\n'
    js+=Path('static/segment.js').read_text(encoding='utf8')
    html=html.replace('<script src="/static/lab.js"></script>','<script>const embedded='+json.dumps({**images,**files})+';'+js+'\npaint()</script>')
    dest.write_text(html,encoding='utf8')

if __name__=='__main__': export(Path(sys.argv[1] if len(sys.argv)>1 else 'runs/street-01'),Path('Trace.html'))

