import io,json,tempfile,unittest
from pathlib import Path
from PIL import Image,ImageChops
import app
from scenes import street,coco
from engine import generate,plan,DEMO,edit
from evaluate import counts,score,normalize
from benchmark import build

class TraceTest(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.im,self.m=street()
        self.seq=generate(self.root/'test',self.im,self.m,DEMO,'nearest','synthetic')
        self.truth=[f['answers'] for f in self.seq['frames']]
        previous=app.ROOT
        self.addCleanup(setattr,app,'ROOT',previous)
        app.ROOT=self.root

    def test_slide18(self):
        self.assertEqual([list(a.values()) for a in self.truth],
            [['yes','red','right'],['no','red','right'],['no','blue','right'],['no','blue','left']])
        for i in (1,2,3):
            with Image.open(self.root/f'test/{i}-mask.png') as m,Image.open(self.root/f'test/{i}-diff.png') as d:
                self.assertIsNone(ImageChops.subtract(d,m).getbbox())
                self.assertIsNotNone(d.getbbox())

    def test_metrics(self):
        correct=counts(score(self.seq,self.truth))
        self.assertEqual(correct['CC'],[9,9])
        frozen=counts(score(self.seq,[self.truth[0]]*4))
        self.assertEqual(frozen['CA'],[6,12])
        self.assertEqual(frozen['ES'],[0,3])
        self.assertEqual(frozen['CC'],[3,9])
        self.assertEqual(frozen['HR'],[6,12])
        wrong=[a.copy() for a in self.truth]
        wrong[2]['What color is the car?']='yellow'
        metric=counts(score(self.seq,wrong))
        self.assertEqual(metric['ES'],[3,3])
        self.assertEqual(metric['CC'],[7,9])

    def test_invalid(self):
        self.assertEqual(normalize('yes and no','Is there a cat?'),'?')
        self.assertEqual(normalize('Grey.','What color?'),'gray')
        self.assertEqual(counts([])['ES'],[0,0])

    def test_edits(self):
        for v in range(4):
            generate(self.root/str(v),self.im,self.m,plan(self.im,self.m,v),'nearest','test')
        result=edit(self.im,self.m['car'],'occlude','nearest',self.m['person'])
        self.assertLess(result[1].histogram()[255],self.m['car'].histogram()[255])

    def test_web(self):
        client=app.app.test_client()
        self.assertEqual(client.get('/').status_code,200)
        self.assertEqual(client.get('/files/test/../app.py').status_code,404)
        buf=io.BytesIO()
        self.im.save(buf,'PNG')
        buf.seek(0)
        response=client.post('/create',data=dict(image=(buf,'car.png'),variant='0',label='car',method='nearest',
            points='[[0.31,0.5],[0.7,0.5],[0.7,0.88],[0.31,0.88]]'),follow_redirects=True)
        self.assertEqual(response.status_code,200,response.data[:100])
        self.assertEqual(len(app.paths()),2)

    def test_coco(self):
        (self.root/'annotations').mkdir()
        (self.root/'val2017').mkdir()
        self.im.save(self.root/'val2017/001.jpg')
        data=dict(images=[dict(id=1,file_name='001.jpg',width=640,height=360)],
                  categories=[dict(id=2,name='car')],annotations=[dict(image_id=1,category_id=2,iscrowd=0,
                  segmentation=[[200,180,450,180,450,310,200,310]])])
        (self.root/'annotations/instances_val2017.json').write_text(json.dumps(data))
        build(self.root,coco(self.root),1,2,'nearest','COCO fixture')
        self.assertTrue((self.root/'001-v2/sequence.json').exists())

if __name__=='__main__': unittest.main()

