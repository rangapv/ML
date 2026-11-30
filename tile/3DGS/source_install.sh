#!/usr/bin/env bash
#author:rangapv@yahoo.com
#14-08-2026


compatability() {

cmp1=`python3 -c "import torch; print(torch.version.cuda)"`
cmp1s="$?"
#echo "Python CUDA verison is $cmp1"

cmp2=`nvcc --version | grep "release" | awk '{split($0,a,",");split(a[2],b," ");print b[2]}'`
#echo "The CUDA version installed in this Box is $cmp2"

cmp1mv=`echo "$cmp1" | awk '{split($0,a,".");print a[1]}'`
cmp2mv=`echo "$cmp2" | awk '{split($0,a,".");print a[1]}'`

if [[ "$cmp1mv" == "$cmp2mv" ]]
then
	echo "Both Pytorch and CUDA compiler are compatible CUDA major verison $cmp1mv"
	echo "Proceeding with other Installs"
else
	echo "Non-compatible CUDA major verison Pytorch $cmp1mv and CUDA major version $cmp2mv"
fi
}

wheel_install(){

wi1=`pip3 install --pre torch==2.13.0 torchvision==0.28.0`

wi2=`pip3 install --user --upgrade packaging setuptools`

wi3=`pip3 install tyro`

wi4=`pip3 install -r ./requirements1.txt`

if [[ ! -f "./gsplat-1.5.3-cp310-cp310-linux_x86_64.whl" ]]
then
     wi4=`wget https://s3.us-east-2.amazonaws.com/gsplat-1.5.3/gsplat-1.5.3-cp310-cp310-linux_x86_64.whl`
fi

tsgsv=`pip3 show gsplat | grep "^Version" | awk '{split($0,a,":"); sub(/^[ \t]+/, "", a[2]); print a[2]}'`

if [[ "$tsgsv" != "1.5.3" ]] 
then
wi5=`pip3 install ./gsplat-1.5.3-cp310-cp310-linux_x86_64.whl`
else 
	echo "gsplat verison is $tsgsv"
fi

nerv=`pip3 show nerfview | grep "^Version" | awk '{split($0,a,":"); sub(/^[ \t]+/, "", a[2]); print a[2]}'`

if [[ -z "$nerv" ]]
then
wi5=`pip3 install nerfview`
else
	echo "nerfview verison is $nerv"
fi
}

system_ins() {

si1=`sudo apt install unzip`

si11=`sudo apt install -y g++ build-essential ninja-build`

si2=`pip3 uninstall -y tensorflow keras tf-keras tensorflow-io-gcs-filesystem`

if [[ ! -d "~/sample1" ]]
then
si3=`mkdir ~/sample1;cd ~/sample1;git init;git pull https://github.com/nerfstudio-project/gsplat.git;git submodule update --init --recursive`
fi

}

#TEST:

gsplat_test () {

si4=`cd ~/sample1;export MAX_JOBS=2;python3 -c "import gsplat; print(gsplat.__file__); from gsplat import color_correct; print('ok')"`
si4s="$?"

if [[ "$si4s" == "0" ]] 
then
si5=`cd ~/sample1/examples; python3 datasets/download_dataset.py`
si5s="$?"
si6p=`sed -i "s|python|python3|g" ~/sample1/examples/benchmarks/basic.sh`
si5=`cd ~/sample1/examples;bash benchmarks/basic.sh`
else
	echo "gsplat missing utlities library..hint do a recursive PUll and try again"
fi

}

compatability

#wheel_install

#system_ins

#gsplat_test
