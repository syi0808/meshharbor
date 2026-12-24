/**
 * three's Basis transcoder builds two kinds of call wrappers from strings,
 * which Studio's Content Security Policy forbids. Swap them for closures that
 * do the same, as Emscripten itself does without DYNAMIC_EXECUTION.
 */
const REPLACEMENTS = [
  [
    'let[args,invokerFnBody]=createJsInvoker(argTypes,isClassMethodFunc,returns,isAsync);args.push(invokerFnBody);var invokerFn=newFunc(Function,args)(...closureArgs);',
    `var invokerFn=function(...args){
      if(args.length!==argCount-2){throwBindingError('function '+humanName+' called with '+args.length+' arguments, expected '+(argCount-2))}
      var destructors=needsDestructorStack?[]:null;
      var wired=argTypes.slice(2).map((type,i)=>type.toWireType(destructors,args[i]));
      if(isClassMethodFunc){wired.unshift(argTypes[1].toWireType(destructors,this))}
      var rv=cppInvokerFunc(cppTargetFunc,...wired);
      if(needsDestructorStack){runDestructors(destructors)}
      else{argTypes.slice(isClassMethodFunc?1:2).forEach((type,i)=>{if(type.destructorFunction!==null){type.destructorFunction(wired[i])}})}
      if(returns){return argTypes[0].fromWireType(rv)}
    };`,
  ],
  [
    'params.push(functionBody);var invokerFunction=newFunc(Function,params)(...args);',
    `var invokerFunction=function(obj,func,destructorsRef,packed){
      var position=0;
      var values=types.map(type=>{var value=type.readValueFromPointer(packed+position);position+=type.argPackAdvance;return value});
      var rv=kind===1?new func(...values):kind===0?func.call(obj,...values):func.call(...values);
      if(!retType.isVoid){return emval_returnValue(retType,destructorsRef,rv)}
    };`,
  ],
] as const;

export function withoutDynamicCode(transcoder: string): string {
  return REPLACEMENTS.reduce((source, [generated, closure]) => {
    if (source.split(generated).length !== 2) {
      throw new Error('This version of the Basis transcoder is not supported.');
    }
    return source.replace(generated, () => closure);
  }, transcoder);
}
