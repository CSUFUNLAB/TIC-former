import numpy as np
def views(x):
 target=x["target"]
 frame=x["frame_mix"][:,19:].reshape(len(target),6,10)
 radio=frame[:,:,:4].reshape(len(target),-1)
 counts=frame[:,:,4:7].reshape(len(target),-1)
 retry=frame[:,:,7:].reshape(len(target),-1)
 quality=x["quality"][:,19:]
 control=x["link"][:,:32]
 return {"target":target,"relative":x["relative"],"radio":radio,"medium":np.column_stack([counts,retry,control]),"quality":quality,"frame":x["frame_mix"],"joint":np.column_stack([x["combined"],quality,control])}
