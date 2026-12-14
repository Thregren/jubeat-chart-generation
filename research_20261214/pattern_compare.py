"""One-step conditional probe only. Hand rules vs counts vs counts with a soft recency cost."""
from continuation import extract,probe,np,out,json
from motifs import LINES,BOXES
def compare(bucket):
    x=np.array(bucket)
    a,b,c,d=x[:,1:].T
    p=np.arange(16)[None,:]
    def adjacent(u,v):
        return (abs(u%4-v%4)+abs(u//4-v//4))==1
    alt=(p%4<2)!=(c[:,None]%4<2)
    near=adjacent(c[:,None],p)
    line=np.zeros_like(alt)
    square=np.zeros_like(alt)
    for target,templates in [(line,LINES),(square,BOXES)]:
        for i,j,k,h in templates: target[(a==i)&(b==j)&(c==k),h]=True
    lr=alt & (((a%4<2)==(c%4<2))&((a%4<2)!=(b%4<2)))[:,None]
    # Compare to a transparent, deliberately simple rule, no searching over parameters.
    penalty=np.where(p==c[:,None],.01,np.where(p==b[:,None],.1,1.))
    rule=penalty*np.where(alt,2.,1.)*np.where(near,2.,1.)*np.where(line,16.,1.)*np.where(square,4.,1.)
    learned=np.zeros_like(rule)
    for fold in range(5):
        test=x[:,0]==fold
        prior=np.full((test.sum(),16),1/16)
        ctx=np.zeros(len(x),int)
        for n in range(4):
            if n: ctx=ctx*16+x[:,4-n]
            count=np.bincount(ctx[~test]*16+d[~test],minlength=16**(n+1)).reshape(-1,16)[ctx[test]]
            prior=(count+16*prior)/(count.sum(1,keepdims=True)+16)
        learned[test]=prior
    report={}
    for k,prob in [('reference',np.eye(16)[d]),('rule',rule),('counts',learned),('counts_soft',learned*penalty)]:
        prob=prob/prob.sum(1,keepdims=True)
        report[k]=dict(top1=float((prob.argmax(1)==d).mean()),bits=float(-np.log2(prob[np.arange(len(d)),d]).mean()),line=float(prob[line].sum()),square=float(prob[square].sum()),lr=float(prob[lr].sum()),repeat_last_two=float(prob[(p==c[:,None]) | (p==b[:,None])].sum()))
    return report
if __name__=='__main__':
    result={k:compare(value) for k,value in extract().items()}
    (out/'pattern_results.json').write_text(json.dumps(result,indent=2))
    print(result['tap_EXT'])
