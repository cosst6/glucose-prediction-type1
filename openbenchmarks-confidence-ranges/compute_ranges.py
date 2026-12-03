import math, json
def wilson(p, n, z=1.96):
    k=p*n; ph=k/n; d=1+z*z/n
    c=(ph+z*z/(2*n))/d; h=z*math.sqrt(ph*(1-ph)/n+z*z/(4*n*n))/d
    return 100*(c-h), 100*(c+h)
fact = {"Brave LLM context":98.7,"Brave Search web search":96.7,"Context (highlights on)":99.3,"Context (highlights off)":95.7,"Exa fast":100.0,"Exa instant":99.7,"Firecrawl agent":99.3,"Firecrawl search":91.7,"Keenable pro":99.7,"Keenable realtime":99.7,"Linkup fast":99.7,"Linkup standard":97.0,"Nimble lite":95.0,"Nimble standard":99.0,"OpenAI web search":99.0,"Parallel advanced":100.0,"Parallel fast":99.3,"Perplexity low":99.7,"Seltz web":97.7,"Seltz web snippets":97.0,"SERP":94.7,"Tavily advanced":99.0,"Tavily basic":91.7,"TinyFish":94.3,"You highlights":99.7,"You highlights core":99.3}
hard = {"Exa auto":(81.7,1.1),"Exa deep":(83.0,1.0),"Firecrawl":(76.0,1.0),"Linkup standard":(48.3,4.9),"Nimble lite":(60.3,2.5),"Nimble standard":(45.0,1.0),"Parallel advanced":(77.0,1.0),"Parallel basic":(76.0,0.0),"Perplexity":(77.7,1.5),"Tavily advanced":(60.0,2.0),"Tavily basic":(59.0,1.7),"TinyFish":(79.0,2.0),"You highlights":(55.0,1.7),"You highlights core":(54.0,2.0)}
F=sorted(((k,v,*wilson(v/100,300)) for k,v in fact.items()), key=lambda r:-r[1])
top_lo=F[0][2]
tied=[r for r in F if r[3]>=top_lo]
print("FACTUAL n=300"); [print(f"{k:28s} {v:5.1f}  [{lo:5.1f}, {hi:5.1f}]") for k,v,lo,hi in F]
print("overlap with leader range:",len(tied),"of",len(F), "| leader low end %.1f"%top_lo)
H=sorted(((k,m,sd,*wilson(m/100,100)) for k,(m,sd) in hard.items()), key=lambda r:-r[1])
print("\nHARD n=100 tasks")
for k,m,sd,lo,hi in H: print(f"{k:22s} {m:5.1f} ±{sd:3.1f} (their SD) | 95% range [{lo:5.1f}, {hi:5.1f}] half-width {(hi-lo)/2:4.1f}")
tiedH=[r for r in H if r[4]>=H[0][3]]
print("overlap with leader:",[r[0] for r in tiedH])
json.dump({"fact":F,"hard":H},open("ci.json","w"))
