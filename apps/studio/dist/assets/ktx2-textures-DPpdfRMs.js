const __vite__mapDeps=(i,m=__vite__mapDeps,d=(m.f||(m.f=["assets/preview-model-BoO-lHB0.js","assets/index-CwxUoCmg.js","assets/index-xVhjssw3.css","assets/KTX2Loader-wtagfI64.js"])))=>i.map(i=>d[i]);
import{_ as i}from"./index-CwxUoCmg.js";const u="/assets/basis_transcoder-o4Hde_L7.js",d=[["let[args,invokerFnBody]=createJsInvoker(argTypes,isClassMethodFunc,returns,isAsync);args.push(invokerFnBody);var invokerFn=newFunc(Function,args)(...closureArgs);",`var invokerFn=function(...args){
      if(args.length!==argCount-2){throwBindingError('function '+humanName+' called with '+args.length+' arguments, expected '+(argCount-2))}
      var destructors=needsDestructorStack?[]:null;
      var wired=argTypes.slice(2).map((type,i)=>type.toWireType(destructors,args[i]));
      if(isClassMethodFunc){wired.unshift(argTypes[1].toWireType(destructors,this))}
      var rv=cppInvokerFunc(cppTargetFunc,...wired);
      if(needsDestructorStack){runDestructors(destructors)}
      else{argTypes.slice(isClassMethodFunc?1:2).forEach((type,i)=>{if(type.destructorFunction!==null){type.destructorFunction(wired[i])}})}
      if(returns){return argTypes[0].fromWireType(rv)}
    };`],["params.push(functionBody);var invokerFunction=newFunc(Function,params)(...args);",`var invokerFunction=function(obj,func,destructorsRef,packed){
      var position=0;
      var values=types.map(type=>{var value=type.readValueFromPointer(packed+position);position+=type.argPackAdvance;return value});
      var rv=kind===1?new func(...values):kind===0?func.call(obj,...values):func.call(...values);
      if(!retType.isVoid){return emval_returnValue(retType,destructorsRef,rv)}
    };`]];function p(s){return d.reduce((e,[t,o])=>{if(e.split(t).length!==2)throw new Error("This version of the Basis transcoder is not supported.");return e.replace(t,()=>o)},s)}const l="/assets/basis_transcoder-VXdx5NbI.wasm";let n;function f(s){return n??=(async()=>{const[{LoadingManager:e},{KTX2Loader:t},o]=await Promise.all([i(()=>import("./preview-model-BoO-lHB0.js").then(r=>r.aU),__vite__mapDeps([0,1,2])),i(()=>import("./KTX2Loader-wtagfI64.js"),__vite__mapDeps([3,0,1,2])),fetch(u).then(r=>{if(!r.ok)throw new Error("The texture decoder could not be loaded.");return r.text()})]),c=URL.createObjectURL(new Blob([p(o)],{type:"text/javascript"})),a=new e;return a.setURLModifier(r=>r==="basis_transcoder.js"?c:r==="basis_transcoder.wasm"?l:r),new t(a).setWorkerLimit(2).detectSupport(s)})(),n.catch(()=>{n=void 0}),n}export{f as ktx2TextureLoader};
