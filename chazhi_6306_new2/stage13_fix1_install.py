#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage13 Fix1自动安装器：只替换已知版本的三个文件，测试通过后可启动训练。

在env2、chazhi_6306_new2根目录执行：
    python stage13_fix1_install.py --root . --run
去掉--run则只安装并验证，不训练。无需网络、解压或升级环境。
"""
import argparse
import base64
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid
import zlib

RELEASE = 'stage13-fix1-installer-20261106'
EXPECTED_TESTS = 33
FILES = ('runtime.py', 'test_core.py', 'test_production.py')
OLD_SHA = {'runtime.py': 'b7b06a406eecc6696b86b6c4c084bc09d37d631ca0c349567d1376f2621b3e37', 'test_core.py': '452497b61406cb8220adff9c67356dd47b8cd1cb76af1a586370bdc5470860da', 'test_production.py': 'e888fcafd5b922733323bcab5f0ab97c819e48706c420471ade26d2b06613e22'}
NEW_SHA = {'runtime.py': 'd86895176d3085a332b6e4b86f12ed87f295fcad0d3cb82826ce9367e285ee2f', 'test_core.py': 'eda283393e3634b37aeeba2b39c9ff2809acc97b6a8189f2f83139a9bbcbe2e1', 'test_production.py': 'bc406d67b9b627513b1bee9b291b15fc559c4686186209177769487d3b9b88b9'}
# zlib压缩的三个已测试UTF-8源文件；解压后先校验SHA256，不执行下载内容。
PAYLOAD = 'c-qZ<dvn`HlK59)vXuj1Ll7U9ZIOqo%Vv}Ow)QUN+IVj-VOS`T1SzaQ0tP@?ib_>Zc71jdJNE6yaS}UmUcTgVXFIof*s&ew!>mY2f8{Iux_bt|;6X~Vvs>#p5;>UZ>FMe2>DR#PkNcxxXb&vSTYJ1-di*8&@3;1_>z)k8r|*w%ez*1BAI9e|ZU1m(>+?4z?>rdacxUVWpWx?TPQCKvzaAU^@!a^$Yg=z!d+Im8c(U}YZ+c6?kN2-^-Z{Vd;Qj4y-VR;Av!r$0foD6`{Bhq7-QizOy~^f!X=o2T*AGh_*IQFd{f=4+LNm03(C!3k3Gs@%3`YZRtz-tJp%=Fi@Rx=?-yM{+QD{3si9b0IwGOTDr0Xw7?azz?+a3O^+qE2k@0<3}9`+5#4T6`3FAcj^uhbsdPS+S<54jVrsw<{%o5N5IEUT+_trfdtDfO3zCHUi8;m99~FmZ$yESa9A;-@A0Ik3!OkcNZJo^QK8ed_f3iWa&uhaO>KjzYI%1|e@(J>TlsI8`+NGHjF12+X=f5VUa3vsfRyN8L(8H!Ru1k}P$+k)%qUQP-4|IuIbRO8;g$BkO73cYRsfKJ&%+_0PBd{9t_dzs487n7nmsa_*I<j{RmH_g7M4pfNHD<epcn0_b+Hau|N~Jor^K!{q80Ti33$8GgL~o^&t>eK}d1lEPcp3E`3nONjeGBS9|!4wxeAegDJOTc1C3ta2Dwar@S7_=3m*4{v{TZt~45$jP6anq0dcE$C;ZV{6Bekfo|tDFKl2`L6(oH8k6f)zzOdoxs}s?%L-4_qK07*!uov54OeVB9(u<e-6p?=JoM~%Rhgnau|7=gM8*#t-5*dJj%@d3**yY?OeVQZ7Gb}{NerWTd$12IXAw3d3^Qr@uzQ(|L;{0sLeY!CYQg($$oerNIyQ!HzNj2)ADU^_Z-&@D~Ge>a{UywXiG{KEP{!Q#)qZYm_5lbok5c!XqC-NKh=mZ@g$GwZ2M#8bv=+?`(?{Fday4fPAc%Z+D8q+2$~TiHb0Hip6r@~-?CAfXZq&A3N1g771i-|fYOv4%k)WfeKWMAmU_~%`%ADTR>xdpJ;WC1z@{pd02|BfEa}Jn5y+_N!PK}Eo$!jWhh8U5ze|dNBi~lnR3^!|jCkS2Dj}s=3IRCgpxrg=(`8&~mRpEU$1#JT^t9Qx{O3c<<MSYrh5>Vgh9L)*(^J_bG1*~loh8_)RjUJv5%3H;repc~bM7!k7XRQ_jmGNqvq232Mvp<UCW5EaPu38F*5gkZuzX7P3we?s2B3R1bKq%kT6CYMhjPSFF{q{#lR|1m0<R>C4}cbI;dVF3EeLSe0CU%XZS6w0&<I^)2ur7ZR~kdzv4%2^Y~T(V!DzrG3P%Mpa2neXJz2XJtLJE{f!*<4Jxz?JM6GQz>?}#Gq%Uw3o^3wqO5YszExD`?Rq8CFkAH|$%wSoZoB$%mO@dOVp9g7pOZChyEKp~_(y(xOR-mUCI@xn#N?{hppF#sap499jh0RfCktjkzml+}la9xT9^p=(RVY;8dGwc_QQDEtvWkg<1HtV2{pJ2KWrj?aKzSBlS`oQD^SwiT?HhVZ^R)f}YY>#*an8Y6#0)^7*Cr_ECgu`rW7#au!$RTQ&DVW8~OIS5hNPAt-XyTH%N{N=9=mavh1f9TastMR?Z{FU#b87R>7vr1fCYQb@WjeX?_2lg@;SkxpcN&hv&AV@UOKX7*lj>HlXLUk*#Ts9D9nY-!=p5rV+AjJgr)jKJ5N@D*Mlj)s5}AZ-6gW1>5<%rKTl9<0`o!XdMR7|7+u}t?N^1HkLi(7V+0mFF2JcZY`S{9%h|=d7JtrUEf@6B?>swo&-IA0&YS@R?t!>7OTzW}ch>AkkgGf6}S-pVi&q`p3uvLv;I}i2;SoxFBKN^4V#{A~}cgE-59>4qf_|$!{skVN9WBcy^Y~Fb@rU98oAB|66pWOHa%$@C<H@5EmKDJp%TjJu46{KOHuP@hEV(|s>1Jx`mq$HQs6;zQ-_|O}$jIP}Yp_d(60}#TE1SAkJ2I$oZW&{eho5{Ex7@;)`V9!<*W&)wJ0drd(e!x~?+8~~VT0J$uRy<A!l>!`4GPuy<*}=p<qtF2vd{*D(SlV54Goec}fT+3CN_&dFo}sD<WJ+Jh>=h~PxPg5Kf&-@+1A8b}rU4T)c)G_fTDU*~Kb-F6yu$RZD4HR3k4}CvOP;3|IBD1;?W74BkA0SfZk>_u<Fx#VBEURphfAWN!@ICwS;jyfGZKrSrquKLf5x;a^!N-7aqhKYXUTVmV8!JQNoI%(ol$j?HWj<>nPaodCh&4HQ@k<~5@!Dwjvn&4ib%DqZa@V9Ld{u+>xSlXOUc6m(MAA;;+>hA2;p?~MBQk8E0jHTeM8Cj6t&4NK)G(nE2?-MFfF1_{vDy}beR%cVcQ}r#ZWCr7*QuY0FKVU74lYwSN33O&oon`Q)iZStfb9jLbqLK+6~a;BxtAiFYdX<dafls*U~)`O~rWvwOAuzNzJ!B$6PD0wGz#hSeVQ)jP<AitL-dPgoxQcx#)}-B+<EhT;~(4OYX8%Cm&QI!_K!HlPnGk%?qhs*2-$4-3p%a6KJ4k<5j2|!_m+(qJUGST1%_^M#{Tm{&^gSVqmRReO)*+>QQV**u6Tc{6p$=qbWKhk$?2qe}$<;n^9>1ujoS$_98&eLvZ#Ggc`(FA}<=Wy0u!!HyPzwRq8kuQ}W2FtQT^rp=Y>LiM;h-<b;9VY$Xtpk_fcP*Bn!!C9wWrZ%UC)()0mN9#`tf=7%-To8Bktz@47LBNV5PG`JbcO%M6Ho0wHS;2KaV^vQ(|%+m2lg{F>G;#C@4vI7d}VVIzm5)7i0W_q4A?8<UVI3n;E-04PVp;K1-Wu1>}mRk*{qV_9sLxq#vv2-?Cb}DmDS<%ckAT;lk*$2_Qu;z{`N~0eQU<-Hbq3QIs72rMBC%ZxJSLXU<Wq$heavm&0#$DFiuItE=Lhhl%18!(V`G-tXzXF&#4xIcHnslsx)XG)**vF3xsb~<Bc6WJ-tUJ~WQSVzDk?tX-mD4-1ZjJTM?gBMKXt`Rc?5<a83r8|~Wl(*HQJnIXtVXKDDyiXCvk$AW*a#A5p^gzXO+|GpIVv@n;S)R02+XbKoY+K3pv+jF+gYM0cSWs=XCPY&ssQRD<MQZ}(jasaZN%oyY9~B(<pO%Z?&||{Rpzo`&b7H@XxOSSNjB9s;`FkOYfan9gKFx#634mG%G<hmd3@vIJU5mnuYI=t(Yc+E?vC$X7~lME`{teTmlr0Nz64KieEa73{;L?`{`CL0zrN0L13RZqjjwz_tBd`+6r%&~|5&x=7T~xrSB)4A1Mqj9QOH@_Fnib-o^%an83r^m=62*7fz5sE1lV1n)ishsRl?}0#6rpe{}yeIXNF5UGKo71=cRaGwciDBo+Sq~^aAU|4#Kp77MLqm7jzZaFgQTQe(6{O^&m4)VjCwZkLj4nNNr|O`h&>5ee=Qi(=(H|z8hb72k5(f>o&_-Oy2%-`@x^aXYOuYxjFv+l2kBhQ?k3DDeQ2KLKi6C{QK0|c21w)`u-+*?DxJ$U;WOh?K58&!?uPiHduiJfGD-V!SY5pi_j`7ytQDqXOI16eEZMQs;*31)y|po&@%bvjh$21_Jjo~U&I3m%rvoKtN>@DA!Za&nWuBMUOPLv`oDX@DT7A=yFJD^jI?~=bB?^=YZnEMZvT1wANRKI{RuW=eDPeA2fM;BWM5gzYBq+P>vhTP^%zckdbH*ZdOCalbix*<hbc*_cbz@5l5xJsPoQAA$omb%Ll<IwI*;`=vN{tD)F^g<CkNPL%=T)<a*6}%=}=Oj%T1QpY9&4tc{1QgVY?BGJk0r8U^6kFso7EvHd#1P&CW1m!|NQWf-cE;G@5XB+6fx)SiFqlJmt<8Aoj1skxL9(#`)DpI>H-(o$GhetZk6B5a{b0jW(c8*`MT8OLDl}sSX4hhyGffjcz8()%W86BrvSij^%}=U$YVeS~_O%tpdR8=%BcODskHfrQH%^Z4sTbqnkLmm2t2=-v({fleTYvwf)1H(t6x|<H!5&vGa{3fhSkL*g5qc^pVt_GYWY0sL^o&>*2@}4|~`JI;!-T{E1&;B##+O5<4))Lql`7Axb7&MBQ*_l1>F7kx^hVVJGXP$q0xGNKhcFl;r#|L0hC#x0oL$&ZU%=KApSxf@q#rQA{K2IwqOYjQ0qiRZ&^h<E3nH4%R8S15RRomH}FXx<48Yc}_Fm1sS+FIMVNE9oKOzj2ul3%8<$tw2C$G!Zm|<T}}nrKuSTCd6v0s46K3cuNfF_31)zf7diz$;x*)PeVWN1$vAA#iIKfxI@S;@kd{t8rvnw`hsz98O`?Q~i4~SL8sGYE>-1-dm?+a{5J}tkD^PC_@s7pCMK$(FG}4#y%$SE7@5hu$IhzSCLn?+rzCvnWnUGA4c@)o*4`;A>vo1r9&tXl&eiFpk1#V55!FA-0M8u;Mv(AdcEWc-TT;LMRmuGB01w8hKc5XVpjwr-XFz*~;G+nNcw+sDuOd~6Wtj>(k$@y#G;q1Ks!Q|>|JMUhc#^B)ayB*NOT`_EqJ`U&H_&JNHB>KNRg|C43{gtWUqQ`rLCaU{r=s$@Oc?+vysHn&DU7&1eTR~DW=7y%jXFibRSG-Y#P0u$wAv0>HZ)g#Tx4%6NN&~ZrH_x*A!JUu)050e>DhHkgB$<8!%_k*-+Q909%*&j0rim}9$|$q$F0<O7fD)tus2<-4pvSPQ)66RS!XB_O`t%vq>9i0m5!7xma~OTQt;gTys|OC$$|`k<c8z*OUs#7JOZ!;~eD%${Z!SEs_1+&QUwsVjd7O_PpFJ}<|1suo?_a=rv-|IiPoHH)W!n#aKe_zh<5TbMoO&&lqs{OW+Kd<x!~+&n^hBV4!q%pgr=Qe1P|?Z@b+R<+=w_6kf_r42F%cB)Gj4^f)2|I?yXfnQc~CE{6DD=7(%UFaKD-S+-u%{Qf5bq=S7_HEgI#*Jw4SD6U8_R(XYHS-?7SiiW{TCiNA_Yi7}>BoGhvlR+8AY&FRfdvv=-{qtXGbfTN}IJ*28e7GtIDpGm#%wbl?mck8bJYM{(~W($lFu&hSjJ%Dw#I_`)spFooCzdZ5>?Z(V(3>)zR||GBmE*1OxcZUJjf{`?W><nhH@z}cC~f=GX`Sj~D86{(9c5j6_WkT=1#oqFKF`ZDopbGemdltkA(Wv!;{)Ye8?=yMvXK3#XI68dz2S_jc2KR9lHNw5KhKYG?)1EZg7i1eHpKP-^AONBsUm!i(MN=?O6>ZxE(25w*>v#^{Gqcjt*t!p<xPO%i6N{V7jY7S5N@x>3u7cb%#UjC4Iwe!$<`_`q&*^68E{(F4k)y+F^vZC<GJGWr?_V+g@7cSz#``QoNx9&>Z#XIT4X`KYzRN7fIb;WSQ<7(+~SX>BZfuF8g-+u7j)}?cQIrYl;%7>E=u5u<j^%=BmUHQ+g_dgk*{g3U>KEbb7uZ?ehzzTNoE30<?<GIP(H@05=j^Pd*HokZkRxrN*;m(;0aoN=N_qR6heH-^FDr65qf_k=NsUt8y5LaG|jvl488aj5n6c@ES4sYdsaN$CSWAK$f!5B(h-~POf+V?qgU<IDpv3QqgK5gK3;*xg{S#M?;y$37<E%4Xt?x(gMxXc9WJ!*dnd3FzV_ml*|8v&pphGC#)%JA8EFj2ZA;=~9<fZ-Q#bBvy40z+7FSAK&b>KB{cYRcYMqf*;wSTt=kj=md!lNt+w(YAn|el)_u<i9E6)blOtWy=Vc0G%b*0Z}s@(;tA%6#96D0r86L*B;nUBh!heH+`_kVxk82s==Eu0?uRLZmfs7#%F4JU=9J2fmaFS$`P&yLE{J!>tjzo^{XeJeR^I3_UhSv7WY;f&?!2pGRjG>s)d0Gy;)JKEtb>>sMFBkUn(l_mW_J??WBJ^7mm63afDd7s%Q9BraKb4d`La49#vGD9J8Sq^)h|mT$6EDwW4aZmI`f@2B}pQES<*k?pSNlB?@6wQ-d*87^Z56TCD?zQiFLA4bBP{MXS>|@`{eAm71bTu)(-$(tpXrN=*eSZ>Z6kqD$bogi96}gmWlvbMDYtlhk0~E~iq!tgMg3LNkn^b<!|o`ldAEIwmx98)Dp)2T=pqX<+2^^$sfTj|RKF9tdB+d&KJ~t8*1`ewJqDy?B91d@ChNaoLvBO%*`Hfpdud!~IDjhF!srEGu;y*X*j@Ck_e!ABO*rw)DzDx%)&dg$ivF(!cN9U5VQq0IrMk9p$sBQr`hCbaKz(NzXC+LG%Dbl@P5ZhnR#u$_g0){GtQMnn5~G&gl;sb{MRq(O`%%ht9IxOtu_W_XIHypG0XX>blf5ZD-9mvAAFiq<T$LrC>Cu8LY|}S{7N$k))+s(KZyo``=%X7_q2mPObvZ*!p6o^$@nckZoO1gasb|_teuG8*}`HOzQ%*rXd}|){R&uHPTCgE^bW|F>MJ*YK(SDD$Unniax1CehQA_;}#~-;u8qJK4m7CJpP$_f?iy5yFzV|75>J13ZKXwCs6pNVMGY#CADgHgSfCT9zo?uN?oX(6*MI;sRhwWS8F%YWs^p}Y^ixvtyEgVWGu==wNE^{q)W#R8&5uU9B($|Z+}HI^DAIgHEu}X0Xrl-Vb{RouSpFKA`qABtAlvL%-s^Tpd2_~%+DiT*;^<4HW<6QgEvli&52n5#f&X)WMD7!Q9U>|0>iQTW@pWaK(X6UaMle2LNMfeB$N{Rb|1YLJ$=zAT}hjPDj$F&F#vNNYhU_7HgrW-p4cNX6-$?vBo&)sN$8Z|M;1Jx`!Bib-0W4e6ify!ec?)ZEOP^^z#}Vielpk0O36jC5*{KYp0f%{SiWAeR;*#^<P!Yo+5ugV$p%e0PeioM(koM8Nv5FYwtt5XA>pq|5vk$)g7eK_R)L<`hb-aa0y*KPgsdp3Dy0ku5%=(A1O^ZpSqX4}FYX8{0g%PaftTYOQ%}wTtT;PVTsNBG>7rY5g{uJFWBK9JC%~YRW%Hj+MPpaoGDFiNY2IQfs_y}6WRW}yIvMgN4k2!a0lPm!2QM&|Ez2{=eZ`6=e$OgLWLO89da0#k=2ThHt{U}W_dGLw$ok0##bk1z>*WmSJmjQT0(|eVr=yg~t?}D-RCAZQ(a7>`K`zxs8_w?OjM{j%@lb*;K%(m%iaJ}!n830!VqI|msFExwq2p$C3zSKk<Ahn2x@V%>l*^P5B+gH8Haf66@NPgmBB<2$&Z$?33-5gL-&rXXxcAqn_<~<seQQ-tlHO|WaxMr<UWVAMoeXya_D0`#M_ynA;6u<wBpW;+EMcPIS$_5{I5J1Npq->+HRCx+VG66ADJW*u+QLcMl=xX4<l^0+tyG_)!U^z|7;Ymnw1W`N=$QPVD=isE0amIXx{h8}P5M<(nohx}fBWUrzkR+w0~+AbTy6nF_2?G@t5|b~8Cd+3CnGtT80cpT7~>S+Wq>1zejJAXL2ckM66EMP5LdhZ!u^7p(>mDN-L4@E%H446WlQ#y16sKz-a!C@!(I-Gw{Abg60PrOAF5fJrEBA-LPJZO0R+#IwZyh_RXNBSUW^-*`RaaPzc3Ycjl+K7p<%z6gZ<((*fkD2!$+{yELLH-zR??@Hw7Z;jq-BXwopV>quAUotm|(w?=W@)Bd@O|*!z*YvfOGOt%IvsE(=L9DlFXBlnl#R{6jEN&REx2;shzq9>~DmXr<$=1CqALH8rTPq(5>;c`<7P+QnBY0Q2Zd#U3{s;ixIMzgf}Lver_#i^O{4@hG>OiRawH0xAJVCBHUQWX8bpz=XqW1hef%!!8ziMhbnl1_2DLVJc<41T=Es4Altu5;%U%xk^j(t-c+EEQCj8^h>V0EHgg_{j-r{k)f{w<JJ*qT%yj+e{Mg)WA;f=9>IPzrYItYJRm!8S7H}bH02O8wJE2}zl<^1Di}5xO|cs@8^TgHU31NVwVRIpGFa6_$Ds?Bx4CQ?<dNomGNxL^orw=Jx~R3jTo=MZOhIREOp@POa4`~;eHiGOV6V((R1w_X*qFdHr7pe2VK6Gz7!*_lO@W>kD2iRdf%xW@1+aIMX(TX_6$3md+#Pd>6t)MR4;#;jY_OY?`=YfujZTcZ!lK)`o_Ou`Kuz2d<n?Gj0LXz_9?Ue_sTeN~P~tE}HItGisYCo>#^-2!qGqpQv5{owb0Gl55y9b`+vXn%6i(#+!YKoo4=6%wbY0+bB)>^MtMS}yor95^=cK=Z?Xn=uVWt#Dqs{W-JY*B8T%BKe6Lj!_#l=OX5u2I=xxGiFKcWFsP0YPpOtig`jX7H^26hmjG?=4R+p$f5&43eRXpKU&EqR$g4_Xy?_xUXXGG!Vm;`VSmXFlZ4wKY(-T|>BKYNoE7Dh;xD0zG}5Ja;s(Ua9jncXQJPHZgTmW_@Ab+v=dLx1;ZSJnmu4Pq6PU+xYe#_C48e%5$NS18T!XGXUH&3sXzcy{6qfiUzN-%hb%J%Jot)QX$Z(?s`?Rx{)D8x*kp}SWCr#cfIP@NCII4rSOg(zfuTh3Ki%MG&F7_GN}VC^1<LE*3j5=`DmcU#v=0>HMEBU=5wfmi8Ldk^(@$CST%=cJiA52uLrVgM09yyybwq@?%`ITq84g^ICD6_pP-m~Bk<XIs&S^!XT)8gUBV1zh8fI9V}>bPoy^zH%-4Q|`6^TAW7p76M0dE-no4b_Z*a{tYSa_)(Yufw$N7CK$VX%3kgB8tgDe3Snl0M3m8s^7hjyZw+y~`JBW{zJxWJXzB58O{X)uynIvTf`5y@mH^a5OAp;1bX0>R4sp{Y8qS+BJ)hnpc7IgW-!*0qN^?!=Vq<qSxzUI-+zUA!o$0KW7I;j=#@1``(-PzWZf958$kzr2>rI%?U{1X<?U?s5gZdHeuh7gIh?&i*QZaY)rFYDG&xR8k-aH$7MEAUDfuMTP%cYLs`cQpUciRTo;tDEx~R1kAS~pcrQZ8-a=@$}kFVdkIN+_{N?k)u%AWLP37YaXZUK8@Q!w`ZiB6n5zX8wREqm{lW~*XHdB0b+UWmU>|r=9iD)CN0o(*a#O07tF^gu1^$-G3-yIX_<OK?v|h$wv-s>VG{N7ZXO*L=XRTQ!qf#5tmg+#(nhIo;>{YB9fCemvsA9t!Z>UB+UQYE8&$&<+YD#2FO(!RdcZcl^4{iY(w6~Q4$296vQ>i*+T9+58OO16Y2)TwDd!L3}kTzLiXOvniaCcXM8!&$~LbHPmOi&6&qO;?7R){;#tVUj&r5$GnufO&S+o#LnsIbhS6lSCEdwCZ^HGPwX<ZPpn<e;&}gWW~dv7$>3yUM(D5`@T-q6gYwxohW&>*Jy%y6YeuJJzZi8OE4S&eqq&ch&f-R<coMIGlB|Z<DeeIle7R>OGie;Hk>!P<7rhgHZFrYyvXBEVeDVbv1&}_4M8FY{XgO_%No!Gd(FXf{o{bKk`DESG;E4PLh6efgWc_h2DgcmY{$dHmWvc!wQl>sq{`#YbGI<k{V;hZ3HnPBLB)-Yr9|{{xa@V-|PM&rhgmOVB6RIX}BXkO_AZ6Z0PK$LaHOnZxBA|w%LA(P>L4E2<Tle9SqK3TFmgmpGrM=0_#UqXm}c{Wu*dMxh=7D`W%})OC&686)Ek3P01EpUzb*;dNzjJQZ_ao2}HFJL{|TzWB?1WC4f1)%ObMFv;5;J$rb`iEwTpzZb39N<@}JJBL<ouKC+yG`*#>!{;LI+r&GAIgidh4;xix@QxmFxFYfxGUEFm;jZcsy>}EQ!$9SozC{z<Y6+<-5x(fd-wDhtFnGvfCfccQrenbv8e`QC6#vC7&et(Aw&cPAd7aL!!ImD#4q3e<X{xfKGL#ijW+<1X;#q!&3fU!c9m$(K#sgh1r!n4Bl$>r;l*RPK+e8Fn+CwERyzP|jIQ?E=ef4g(}>+K&tz_(Wa@!ZxIm&X@AVa4-!Pw3A1&3m70fAl#klHd9G50h`+m|QwL`QU1CxqJKtON?h#u}5{*T*dCGtev-K3h956I`?UH<_8Lk-g!N>T8c}olQQk-Wt+ZvGLA#C+G%ho@Pom4S8xj?)w6ut?FM>n0mJ{vZGV=eQ>*k7{?;^b%vvhGub5yeN~43_JEH;G$7Z@TGvnI??#PEj&v#FX^~?+E!a;;*D!`NhZUDYKP*Ek0D|Du*@ZE(y@`R)()}9zV0ZM<?eK!dU{(G2As7r@yn|EF>A0FSnzWM#to%cTm2{*edCYGNJq`H}&7M3#NZ#{yCoz%lw^MO|6rI0X8u9VAjoy>xg-38|Wx{}7hdqj8cY`t}D^X_NTh9VZS9*g_$QqC&4BA#P+?9gDe8%4!!L)S3<wjH7gfyRdkHt-DRo+)#DJr!l|2paNBxx5I>f~8TwJLS3ZBJqx7tpZ?!0+ZNolousM*$?1KxmK<$Mu34MYjf~53%FvGYnb%fCvY5jID%cBD_7^}jT_UT{4&6}VjfHlqy^Rvr))t&XoO@(l4E^aKm|gK*%|pU`5hqY`N|;kq@EJk2K>~(r~wx`5rCE+wU)(Jp;#45!Br5fKs85QJJdUlWe#ztv3yg8-T+vqUYbpCS~Expr&%nifhsLDfP9UDUXct@h(s;V+7%RVga!`uLJHO|hk_!4qnFUfw^Fbq4$v%+3MeiJDPAc7>W7@l5mHEZ4-Y96x4^>aWoSA3*@3F4C0e?)C}jzbRUHMC&aGY`e6_V7vZV*Y*$roSKN=~<FlMeo)J(9B@?T{gm4{wOQMpP^QzpI>vtY0!AI_{!a(`m?jWwq&6n->|v@;NEeEQqXdv8mP_LQ;7e6ypwX0s`9Q^Hw90;z@h=Gh%)krzFhwiZ!}M(~tM5pjJBRuO>UfEUo~8DPr$zTHJt6_9glIA%UGI*n0M6jmB2uet+Xj6BWQs0zkLDyqw{!uvRaVNypp$D^320H$`F;+RP&6V6v$-4vrhoPR3Jg{d$%#2k94{|<ae3<3}El?6l?T(=4;8%W2<=uv!FjaD^l_nND)^D6+xY}*dHL73Pb;cI))+gPQ@WJ_&Iuupc+hW+849W0PQiCDA3R9m!<Nn2|ld|IanI*X(i22!gna!xQ?6VG6nA>JpJl)VxvUJTt<OU=Xb0$`O5*9yzMIQwGc$i{+wv<Y9vh%2gmu#rxT_@Vt*h^g?&wN9`iHB#nnGq!KhM5(8&YbiyidP*4hC}<^C+i2n2FARV$dw50ATFt$ldOt<Z;9ZT+-IbI&1wbNhl(W&hpI{|f*~u^LK=mhG+RmBt<4?~QE^TUoD6bB6eS?{nOEzBmSTk%i5!i*i9M>@R)%SNjFEadv3!j1pzzcbL&lVyd>|YpRQ>m$opj8Duvix;H-j@a{&B}sc&_w|T)`i|TEhmA6`cbvq(iayO<Ce-o9h;6EIU-he<)`HRg*h9$C=<0^kaDE!i1BfbWJq#sxHZ`8Z?FsIes+MhH!GDoCm#Hnq0&ut@30FfG#VHu**|*6+y`z9Be{sM<Pz<NL`0HmSy6@0dt%beEz?T&l4&h_$MlGBRQ7gfThR}hk=gDw=PGKwM(0wc_+08W>s9q|i>K*kTGh}Mz#S>-%lCPqrDMLa)#&eU3Aw5Ih<LRHb2N&d9cfLUzw#*aM*+aSU{J~PAUWOsXlQgOOdns7GyQ$ZCcD4=_s)3*98y+~7SoJau~wX9re{Yp*=4q)i>NoMjYmfeW;irs_Qk^4j{-00<-N^59dLm!L3LH0&)jR&-%Dn&#F>SeX`Tzt`Pxrqi}|jbWOp0IUN5&XuqzmB(16C8XmF@h@CJHDmquZ4?&w@#_p=!!KAhPw{CyQXjYb#butn>Fogc{S5_g8M;<~zUSgOPC%=8L+;q>|&e8c*XTt{HwCCdtv_@uO<WKqi{xcB*54Z*2JLhA`VgeTnEV;xc}&Sls0DRbNq{1Lwl0~rbHUiR(=mX*D{xor0PG8U%4FJnPP{llzKp}ksGVdiY&k=>}#3wE#(i42QTsmST@C8R6FI+FoQh+JTfdbhM>1d?CT$M;9TTFOd+bo0AQ1&Hl72@k0ym|@PdgKodsx9Ek|NE!Hz31jB1i4{&2?I)WccKV8ED(^ZIiVh=qDqcfwCSidUP1V|gBL#IKbdORPlybS5mcoEf+A)1duZz7WjJ@*d^7ZW>u8hA#Cu~nlvJYG{(S|gfpOq#zK4ou)!mQiXQ|z7I;~ST^Uw?J`v;P`j_|M6uPsV32<6HP%|MbWE=kSGDS5L8jDVhJH%RBep*}nPdvp@gU_Gh1LefUc5^?X@gOjR1>9*QaagKg=hmvSm*uM~d%|2>JCb_PjzJE(9bqu*XOpo=+jLQ?BSq<*KqF9LJ_T{?l-YH(CsCS=g++0*2#NWW78r^J!$rDCzV$D{*$OJ9)tS5XUItxyCa`hf37lwcYug2#R-c{~V51_j@qH60suXq|NIp|vN}rb68X!FUq>d*=Hhkj8kX@-2|mh_0C{@2p?48LT6HFDzHzpH;)tbq|#_-}wLMc7cH'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical_digest(data):
    return digest(data.decode('utf-8-sig').replace('\r\n', '\n').encode('utf-8'))


def decoded_files():
    values=json.loads(zlib.decompress(base64.b85decode(PAYLOAD.encode('ascii'))).decode('utf-8'))
    if set(values)!=set(FILES):raise RuntimeError('补丁内容列表损坏')
    result={name:values[name].encode('utf-8') for name in FILES}
    for name,data in result.items():
        if digest(data)!=NEW_SHA[name]:raise RuntimeError('补丁内容校验失败：'+name)
        compile(data,name,'exec')
    return result


def atomic_write(path,data):
    temp=path.with_name(path.name+'.fix1-'+uuid.uuid4().hex+'.tmp')
    try:
        with open(temp,'xb') as stream:
            stream.write(data);stream.flush();os.fsync(stream.fileno())
        for attempt in range(7):
            try:os.replace(temp,path);return
            except PermissionError:
                if attempt==6:raise
                time.sleep(.1*(attempt+1))
    finally:
        if temp.exists():temp.unlink()


def install(root):
    root=Path(root).resolve();package=root/'stage13_production'
    if not (root/'stage06_models'/'data.py').is_file() or not (package/'run.py').is_file():
        raise RuntimeError('这不是实际项目根目录；--root应指向包含stage06_models和stage13_production的chazhi_6306_new2。当前：'+str(root))
    print('实际修复目录：'+str(package),flush=True)
    fresh=decoded_files();before={};changed=[]
    # 写入前检查全部文件，未知修改不会被覆盖。
    for name in FILES:
        target=package/name
        if not target.is_file():raise RuntimeError('缺少已安装文件：'+str(target))
        data=target.read_bytes();before[name]=data
        if digest(data)==NEW_SHA[name]:
            print('已是Fix1：'+str(target),flush=True);continue
        if canonical_digest(data) not in (OLD_SHA[name],NEW_SHA[name]):
            raise RuntimeError('文件含不属于原版/Fix1的修改，已保留且未覆盖任何文件：'+str(target))
        changed.append(name)
    backup=None
    if changed:
        stamp=datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8]
        backup=root/'stage13_fix1_backups'/stamp;backup.mkdir(parents=True)
        for name in FILES:(backup/name).write_bytes(before[name])
        (backup/'backup_manifest.json').write_text(json.dumps({'release':RELEASE,'package':str(package),
            'before_sha256':{k:digest(v) for k,v in before.items()},'after_sha256':NEW_SHA},ensure_ascii=False,indent=2),encoding='utf-8')
        written=[]
        try:
            for name in changed:
                atomic_write(package/name,fresh[name]);written.append(name)
            for name in FILES:
                if digest((package/name).read_bytes())!=NEW_SHA[name]:raise RuntimeError('写入后校验失败：'+name)
        except BaseException:
            failures=[]
            for name in reversed(written):
                try:atomic_write(package/name,before[name])
                except Exception as error:failures.append(name+': '+str(error))
            if failures:print('部分恢复失败；原文件备份在 '+str(backup)+'；'+str(failures),file=sys.stderr,flush=True)
            else:print('安装未完成，已恢复本次写入；原文件备份：'+str(backup),file=sys.stderr,flush=True)
            raise
        print('已备份：'+str(backup),flush=True)
    print('FIX1_INSTALLED：三个文件SHA256全部匹配，下一步应运行33项测试。',flush=True)
    return root,backup,changed


def test_command(root):
    # 独立Python进程；显式导入实际项目，-B避免写入旧字节码。
    code=(
        'import hashlib, importlib, pathlib, sys, unittest\n'
        'root=pathlib.Path('+repr(str(root))+').resolve()\n'
        'sys.path.insert(0,str(root))\n'
        'expected='+repr(NEW_SHA)+'\n'
        'for name,wanted in expected.items():\n'
        '    mod=importlib.import_module("stage13_production."+name[:-3])\n'
        '    path=pathlib.Path(mod.__file__).resolve()\n'
        '    assert path==root/"stage13_production"/name, "Loaded unexpected module: "+str(path)\n'
        '    assert hashlib.sha256(path.read_bytes()).hexdigest()==wanted, "Stale source: "+str(path)\n'
        '    print("VERIFIED_IMPORT",str(path),flush=True)\n'
        'suite=unittest.defaultTestLoader.loadTestsFromNames(["stage13_production.test_core","stage13_production.test_production"])\n'
        'assert suite.countTestCases()==33, "Unexpected test count: "+str(suite.countTestCases())\n'
        'print("FIX1_TEST_COUNT=33",flush=True)\n'
        'result=unittest.TextTestRunner(verbosity=1).run(suite)\n'
        'sys.exit(0 if result.wasSuccessful() else 1)\n')
    return [sys.executable,'-B','-c',code]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path.cwd())
    parser.add_argument('--run',action='store_true',help='33项测试通过后立即启动正式训练')
    parser.add_argument('--device',default='cuda:0')
    args=parser.parse_args()
    print(RELEASE+'\n当前Python：'+sys.executable,flush=True)
    root,backup,_=install(args.root)
    env=dict(os.environ,PYTHONIOENCODING='utf-8',PYTHONDONTWRITEBYTECODE='1')
    print('正在运行已校验的33项测试（合成夹具，不是研究结果）……',flush=True)
    result=subprocess.run(test_command(root),cwd=root,env=env,stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT,encoding='utf-8',errors='replace')
    print(result.stdout,end='',flush=True)
    log=(backup if backup is not None else root)/'stage13_fix1_check.log'
    log.write_text(result.stdout,encoding='utf-8')
    if result.returncode:
        print('测试失败，未启动训练；已安装文件保留，日志：'+str(log),file=sys.stderr,flush=True)
        return result.returncode
    print('FIX1_TESTS_OK：33项通过。',flush=True)
    if args.run:
        print('开始正式GPU工作流；后续由Stage13进行设备检查和自动测速。',flush=True)
        return subprocess.call([sys.executable,'-B',str(root/'stage13_production'/'run.py'),
                                'all','--root',str(root),'--device',args.device],cwd=root,env=env)
    print('已完成修复与验证；本次未启动训练。需要立即训练时再次加--run执行。',flush=True)
    return 0


if __name__=='__main__':
    try:sys.exit(main())
    except KeyboardInterrupt:
        print('已中止；保留项目与备份。',file=sys.stderr);sys.exit(130)
    except Exception as error:
        print('修复未完成：'+str(error),file=sys.stderr);sys.exit(1)
