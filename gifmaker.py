import imageio
from os import listdir
from os.path import isfile, join

rawpath = "C:\\Users\\lukad\\mypy\\timesteps\\"
savepath = "C:\\Users\\lukad\\mypy\\animation.gif"

onlyfiles = [f for f in listdir(rawpath) if isfile(join(rawpath, f))]
images = []
for filename in onlyfiles:
    temp_path = rawpath + filename
    images.append(imageio.imread(temp_path))
imageio.mimsave(savepath, images, fps=8)

print("finito")