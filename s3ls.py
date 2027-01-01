import time,urllib.request,re,sys,html,urllib.parse
B="https://vesuvius-challenge-open-data.s3.amazonaws.com/"
def ls(prefix,delim="/",maxn=100000):
    keys=[];pre=[];tok=None
    while True:
        u=f"{B}?list-type=2&prefix={urllib.parse.quote(prefix)}&max-keys=1000"+(f"&delimiter={delim}" if delim else "")+(f"&continuation-token={urllib.parse.quote(tok)}" if tok else "")
        for a in range(7):
            try: t=urllib.request.urlopen(u,timeout=40).read().decode(); break
            except OSError:
                if a==6: raise
                time.sleep(.5*2**a)
        keys+=[(html.unescape(k),int(s)) for k,s in re.findall(r"<Contents><Key>([^<]+)</Key>.*?<Size>(\d+)</Size>",t)]
        pre+=[html.unescape(p) for p in re.findall(r"<CommonPrefixes><Prefix>([^<]+)</Prefix>",t)]
        m=re.search(r"<NextContinuationToken>([^<]+)<",t)
        if not m or len(keys)>maxn: return keys,pre
        tok=html.unescape(m[1])
if __name__=="__main__":
    k,p=ls(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else "/")
    for x in p: print("DIR",x)
    for x in k[:80]: print(x)
