set -u
cd /mnt/liyang/xingqinghua/MCVLA/outputs/rl_runs || exit 1
for r in pilot_grow pilot_pbrs1 pilot_phiseg03 pilot_gigpo r2_grow r2_phiseg03 r2cal_lr1e5 r2cal_lr5e6 r3_grow2 r3_msv r3_msvmc r3_msvnogate r3bad_msv r3bad_growseed1 verify_resume verify_msv verify_msv2 verify_cg verify_proc verify_par verify_gigpo2 smoke_grow smoke_phi; do
  [ -d "$r/ckpt" ] && echo "$(date +%T) rm $r/ckpt" && rm -rf "$r/ckpt"
done
for s in 1 25 50 75 125; do echo "$(date +%T) rm rl5_v1/ckpt/global_step_$s"; rm -rf rl5_v1/ckpt/global_step_$s; done
rm -f rl5_v1/ckpt/global_step_100/actor/optim_*.pt && echo "rm step_100 optim"
rm -rf rl5_v1/hf/step_25 && echo "rm hf/step_25"
echo "$(date +%T) CLEANUP DONE"
