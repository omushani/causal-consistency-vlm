from pathlib import Path
import argparse,json,re,uuid,threading,webbrowser
from flask import Flask,render_template,request,send_from_directory,redirect,abort
from PIL import Image,ImageDraw
from benchmark import demo
from scenes import photo,detect
from engine import generate,plan
from evaluate import MODELS,load_model,infer

app=Flask(__name__)
app.config['MAX_CONTENT_LENGTH']=12*1024*1024
ROOT=Path('runs').resolve()
lock=threading.Lock()

def paths():
    return {p.parent.name:p.parent for p in sorted(ROOT.glob('*/sequence.json')) if not p.parent.is_symlink()}

@app.route('/')
def index():
    folders=paths()
    if not folders: return 'No sequences. Run python benchmark.py demo first.',404
    name=request.args.get('run',next(iter(folders)))
    if name not in folders: abort(404)
    folder=folders[name]
    seq=json.loads((folder/'sequence.json').read_text())
    results={k:json.loads((folder/(k+'.json')).read_text()) for k in ['trees','frozen',*MODELS] if (folder/(k+'.json')).exists()}
    return render_template('index.html',name=name,folders=folders,seq=seq,results=results,models=MODELS)

@app.route('/files/<run>/<file>')
def files(run,file):
    folder=paths().get(run)
    if not folder or not file.endswith(('.png','.json','.csv')): abort(404)
    return send_from_directory(folder,file)

@app.before_request
def local():
    if request.host.split(':')[0] not in ('localhost','127.0.0.1'): abort(403)
    if request.method=='POST' and request.headers.get('Origin') not in (None,'http://'+request.host): abort(403)

@app.post('/create')
def create():
    im=photo(request.files['image'].stream)
    name='upload-'+uuid.uuid4().hex[:8]
    variant=int(request.form['variant'])
    if request.form.get('auto'):
        masks=detect(im)
        source='YOLO + SAM 2'
    else:
        label=request.form['label'].strip().lower()
        if not re.fullmatch('[a-z ]{1,30}',label): raise ValueError('Enter a simple English object name.')
        points=json.loads(request.form['points'])
        if len(points)<3: raise ValueError('Click at least three points around the object.')
        mask=Image.new('L',im.size)
        ImageDraw.Draw(mask).polygon([(round(x*im.width),round(y*im.height)) for x,y in points],fill=255)
        masks={label:mask}
        source='Manual polygon'
    generate(ROOT/name,im,masks,plan(im,masks,variant),request.form['method'],source)
    return redirect('/?run='+name)

@app.post('/run/<run>/<key>')
def evaluate(run,key):
    folder=paths().get(run)
    if not folder or key not in MODELS: abort(404)
    with lock:
        infer(folder,key,load_model(key))
    return redirect('/?run='+run+'&model='+key)

@app.errorhandler(Exception)
def error(e):
    from werkzeug.exceptions import HTTPException
    if isinstance(e,HTTPException): return e
    app.logger.exception('Request failed')
    return ('Could not complete this operation. '+str(e)+'\nFor pretrained models install research.txt and check your internet connection. Go back to retry.',400,{'Content-Type':'text/plain; charset=utf-8'})

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('runs'))
    parser.add_argument('--port',type=int,default=5055)
    parser.add_argument('--open',action='store_true')
    args=parser.parse_args()
    ROOT=args.root.resolve()
    if not paths(): demo(ROOT)
    if args.open:
        import socket
        with socket.socket() as probe:
            try: probe.bind(('127.0.0.1',args.port))
            except OSError:
                probe.bind(('127.0.0.1',0))
                args.port=probe.getsockname()[1]
        threading.Timer(1,lambda:webbrowser.open('http://127.0.0.1:'+str(args.port))).start()
    app.run(port=args.port,debug=False)

