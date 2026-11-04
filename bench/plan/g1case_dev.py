import json,sys
pkg,row,extra=sys.argv[1],sys.argv[2],json.loads(sys.argv[3])
c=dict(row=row,package=pkg,model="omat0",device="CPU",precision="fp32",structure="srtio3",spec=2,atoms=40,batch=1,outputs="efs",scope="md",threads=None,variant=extra,module="bench.plan.drv")
print(json.dumps(c))
